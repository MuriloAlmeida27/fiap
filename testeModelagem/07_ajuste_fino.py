import warnings

import pandas as pd
from comum import PASTA_RESULTADOS, RAIZ, SEED, tabela_metricas
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from src.dados import carregar_dados_brutos, preparar_dados
from src.modelagem import avaliar_modelo, calcular_metricas
from src.preprocessamento import criar_preprocessador, dividir_treino_validacao_teste

# sklearn >= 1.10 prefere alpha = 1/C; C continua funcionando e é compatível com versões antigas
warnings.filterwarnings("ignore", message=".*'C' was deprecated.*", category=FutureWarning)
# C muito baixo pode zerar as previsões de maligno em algum fold (precisão indefinida)
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn.metrics")

META_RECALL = 0.98  # recall mínimo exigido na escolha do limiar de decisão
# Grades de hiperparâmetros. O prefixo indica o passo do pipeline (preprocessamento__ ou modelo__).
# limiar None = mantém as 30 variáveis; 0.90 = remove as redundantes (21 variáveis).
GRADES = {
    "Regressão Logística": (
        LogisticRegression(max_iter=10000, random_state=SEED),
        {
            "preprocessamento__redundancia__limiar": [0.90, None],
            "modelo__class_weight": [None, "balanced"],
            "modelo__C": [0.01, 0.1, 1, 10, 100],
        },
    ),
    "SVM": (
        SVC(random_state=SEED),
        {
            "preprocessamento__redundancia__limiar": [0.90, None],
            "modelo__class_weight": [None, "balanced"],
            "modelo__C": [0.1, 1, 10, 100],
            "modelo__gamma": ["scale", 0.001, 0.01, 0.1],
        },
    ),
}

# Dados brutos + pipeline: a padronização é refeita em cada fold da busca
X, y = preparar_dados(carregar_dados_brutos())
X_treino, X_val, _, y_treino, y_val, _ = dividir_treino_validacao_teste(X, y, seed=SEED)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
PASTA_RESULTADOS.mkdir(exist_ok=True)

buscas = {}
for nome, (algoritmo, grade) in GRADES.items():
    pipeline = Pipeline([("preprocessamento", criar_preprocessador()), ("modelo", clone(algoritmo))])
    # Testa todas as combinações com CV 5-fold; refit treina a melhor (maior F1) no treino inteiro
    busca = GridSearchCV(pipeline, grade, cv=cv, refit="F1",
                         scoring={"recall": "recall", "F1": "f1", "precisão": "precision", "ROC-AUC": "roc_auc"})
    buscas[nome] = busca.fit(X_treino, y_treino)
    r = pd.DataFrame(busca.cv_results_).sort_values("rank_test_F1")
    r = r[["params", "mean_test_F1", "mean_test_recall", "std_test_recall", "mean_test_precisão", "mean_test_ROC-AUC"]]
    arquivo = f"07_grade_{'regressao_logistica' if nome.startswith('Reg') else 'svm'}.csv"
    r.to_csv(PASTA_RESULTADOS / arquivo, index=False)
    print("=" * 78)
    print(nome)
    print("=" * 78)
    print(f"Melhor combinação: {busca.best_params_}")
    print(r.head(5).to_string(index=False), "\n")

print("Validação com os modelos ajustados (limiar padrão)")
print(tabela_metricas({nome: avaliar_modelo(b.best_estimator_, X_val, y_val) for nome, b in buscas.items()}).to_string(), "\n")

# Limiar de decisão: probabilidades out-of-fold no treino (cada exame previsto por um modelo que não o viu)
modelo = buscas["Regressão Logística"].best_estimator_
prob_oof = cross_val_predict(modelo, X_treino, y_treino, cv=cv, method="predict_proba")[:, 1]
_, recalls, limiares = precision_recall_curve(y_treino, prob_oof)
# maior limiar que ainda mantém recall >= META_RECALL
limiar = limiares[recalls[:-1] >= META_RECALL].max()
print(f"Limiar de decisão (recall out-of-fold >= {META_RECALL:.0%}): {limiar:.3f}\n")

# Compara limiar padrão (0,50) e ajustado no treino OOF e na validação
prob_val = modelo.predict_proba(X_val)[:, 1]
efeito = tabela_metricas({
    "treino OOF, limiar 0,50": calcular_metricas(y_treino, (prob_oof >= 0.5).astype(int), prob_oof),
    f"treino OOF, limiar {limiar:.2f}": calcular_metricas(y_treino, (prob_oof >= limiar).astype(int), prob_oof),
    "validação, limiar 0,50": calcular_metricas(y_val, (prob_val >= 0.5).astype(int), prob_val),
    f"validação, limiar {limiar:.2f}": calcular_metricas(y_val, (prob_val >= limiar).astype(int), prob_val),
})
print(efeito.to_string())
efeito.to_csv(PASTA_RESULTADOS / "07_efeito_limiar.csv")
print(f"\nResultados: {PASTA_RESULTADOS.relative_to(RAIZ)}")
