import warnings

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from comum import PASTA_RESULTADOS, RAIZ, SEED, tabela_metricas
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, precision_recall_curve
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline

from src.dados import carregar_dados_brutos, preparar_dados
from src.modelagem import calcular_metricas
from src.preprocessamento import criar_preprocessador, dividir_treino_validacao_teste

warnings.filterwarnings("ignore", message=".*'C' was deprecated.*", category=FutureWarning)

META_RECALL = 0.98

df_bruto = carregar_dados_brutos()
X, y = preparar_dados(df_bruto)
X_treino, X_val, X_teste, y_treino, y_val, y_teste = dividir_treino_validacao_teste(X, y, seed=SEED)
PASTA_RESULTADOS.mkdir(exist_ok=True)

# Configuração escolhida no 07_ajuste_fino.py (30 variáveis, C = 0,1, balanced)
modelo = Pipeline([
    ("preprocessamento", criar_preprocessador(limiar_correlacao=None)),
    ("modelo", LogisticRegression(C=0.1, class_weight="balanced", max_iter=10000, random_state=SEED)),
])

# Mesmo critério do 07: maior limiar com recall OOF >= META_RECALL
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
prob_oof = cross_val_predict(modelo, X_treino, y_treino, cv=cv, method="predict_proba")[:, 1]
_, recalls, limiares = precision_recall_curve(y_treino, prob_oof)
limiar = limiares[recalls[:-1] >= META_RECALL].max()

# Treino final só com o treino; validação e teste ficam de fora
modelo.fit(X_treino, y_treino)
(RAIZ / "modelos").mkdir(exist_ok=True)
joblib.dump({"pipeline": modelo, "limiar": float(limiar)}, RAIZ / "modelos" / "modelo_final.joblib")

prob_teste = modelo.predict_proba(X_teste)[:, 1]
prev_teste = (prob_teste >= limiar).astype(int)
prob_val = modelo.predict_proba(X_val)[:, 1]

print(f"Limiar de decisão: {limiar:.3f}\n")
resultado = tabela_metricas({
    f"teste, limiar {limiar:.2f}": calcular_metricas(y_teste, prev_teste, prob_teste),
    "teste, limiar 0.50": calcular_metricas(y_teste, (prob_teste >= 0.5).astype(int), prob_teste),
    f"validação, limiar {limiar:.2f}": calcular_metricas(y_val, (prob_val >= limiar).astype(int), prob_val),
})
print(resultado.to_string(), "\n")
resultado.to_csv(PASTA_RESULTADOS / "08_teste_metricas.csv")

fig, ax = plt.subplots(figsize=(5, 4))
ConfusionMatrixDisplay.from_predictions(y_teste, prev_teste, display_labels=["benigno", "maligno"],
                                        cmap="Blues", colorbar=False, ax=ax)
ax.set_title(f"Modelo final – teste (limiar {limiar:.2f})")
ax.set_xlabel("Previsão do modelo")
ax.set_ylabel("Diagnóstico real")
ax.grid(False)
fig.savefig(PASTA_RESULTADOS / "08_teste_matriz_confusao.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# Exames errados no teste, com a probabilidade estimada
erros = pd.DataFrame({"real": y_teste.values, "previsto": prev_teste, "probabilidade": prob_teste}, index=X_teste.index)
erros = erros[erros["real"] != erros["previsto"]].sort_values("probabilidade")
print("Erros no teste (1 = maligno)")
print(erros.to_string(), "\n")

# Falsos negativos: linha original do data.csv comparada às médias de cada classe
for indice in erros.index[(erros["real"] == 1) & (erros["previsto"] == 0)]:
    perfil = pd.DataFrame({
        "exame": X.loc[indice],
        "média benignos": X[y == 0].mean(),
        "média malignos": X[y == 1].mean(),
        "percentil entre malignos": [(X.loc[y == 1, c] < X.loc[indice, c]).mean() * 100 for c in X.columns],
    })
    print(f"Falso negativo: id {df_bruto.loc[indice, 'id']} | linha {indice + 2} do data.csv "
          f"| diagnóstico {df_bruto.loc[indice, 'diagnosis']}")
    print(perfil.to_string(float_format="{:.4g}".format), "\n")
    perfil.to_csv(PASTA_RESULTADOS / f"08_falso_negativo_id_{df_bruto.loc[indice, 'id']}.csv")

# Coeficientes: variáveis padronizadas, então são comparáveis entre si
nomes = modelo.named_steps["preprocessamento"].get_feature_names_out()
coef = pd.DataFrame({"coeficiente": modelo.named_steps["modelo"].coef_[0]}, index=nomes)
coef["razão de chances"] = np.exp(coef["coeficiente"])
coef = coef.sort_values("coeficiente", key=abs, ascending=False)
coef.to_csv(PASTA_RESULTADOS / "08_coeficientes.csv")
print("Coeficientes (10 maiores em módulo)")
print(coef.head(10).to_string(), "\n")

# Permutação com log-loss: mais sensível que ROC-AUC com variáveis correlacionadas
perm = permutation_importance(modelo, X_teste, y_teste, scoring="neg_log_loss", n_repeats=30, random_state=SEED)
importancia = pd.DataFrame({"aumento log-loss": perm.importances_mean, "desvio": perm.importances_std},
                           index=X_teste.columns).sort_values("aumento log-loss", ascending=False)
importancia.to_csv(PASTA_RESULTADOS / "08_importancia_permutacao.csv")
print("Importância por permutação no teste (10 maiores)")
print(importancia.head(10).to_string(), "\n")

# SHAP exato para modelo linear; background = treino transformado
pre = modelo.named_steps["preprocessamento"]
Z_treino, Z_teste = pre.transform(X_treino), pre.transform(X_teste)
explicador = shap.LinearExplainer(modelo.named_steps["modelo"],
                                  shap.maskers.Independent(Z_treino, max_samples=len(Z_treino)))
valores = explicador(Z_teste)

shap.plots.beeswarm(valores, max_display=12, show=False)
plt.gcf().savefig(PASTA_RESULTADOS / "08_shap_beeswarm.png", dpi=150, bbox_inches="tight")
plt.close("all")

# Explicação local de cada falso negativo
for pos in np.where((y_teste.values == 1) & (prev_teste == 0))[0]:
    shap.plots.waterfall(valores[pos], max_display=10, show=False)
    plt.gcf().savefig(PASTA_RESULTADOS / f"08_shap_falso_negativo_{X_teste.index[pos]}.png", dpi=150, bbox_inches="tight")
    plt.close("all")

print(f"Resultados: {PASTA_RESULTADOS.relative_to(RAIZ)} | Modelo: modelos/modelo_final.joblib")
