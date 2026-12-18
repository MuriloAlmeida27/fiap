import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # backend sem janela, só grava os PNGs
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline

PASTA_TESTES = Path(__file__).resolve().parent
RAIZ = PASTA_TESTES.parent
sys.path.insert(0, str(RAIZ))  # permite importar src/ rodando de qualquer pasta

from src.modelagem import avaliar_modelo, ler_conjunto, tabela_metricas  # noqa: E402
from src.preprocessamento import SEED  # noqa: E402  (seed 42: usada como random_state para resultados reprodutíveis)

PASTA_DADOS = RAIZ / "dados" / "processados"
PASTA_RESULTADOS = PASTA_TESTES / "resultados"
METRICAS_CV = {"recall": "recall", "F1": "f1", "precisão": "precision", "accuracy": "accuracy", "ROC-AUC": "roc_auc"}

pd.set_option("display.float_format", "{:.3f}".format)
pd.set_option("display.width", 160)


# --sem-cv: pula a validação cruzada (não precisa baixar os dados do Kaggle)
def ler_argumentos():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sem-cv", action="store_true")
    return parser.parse_args()


# Treino e validação já padronizados (saída do notebook 02)
def carregar_csvs():
    X_treino, y_treino = ler_conjunto(PASTA_DADOS, "treino")
    X_val, y_val = ler_conjunto(PASTA_DADOS, "validacao")
    return X_treino, y_treino, X_val, y_val


def salvar_matriz_confusao(modelo, X_val, y_val, nome, arquivo):
    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay.from_estimator(
        modelo, X_val, y_val, display_labels=["benigno", "maligno"], cmap="Blues", colorbar=False, ax=ax
    )
    ax.set_title(f"{nome} – validação")
    ax.set_xlabel("Previsão do modelo")
    ax.set_ylabel("Diagnóstico real")
    ax.grid(False)
    caminho = PASTA_RESULTADOS / f"{arquivo}_matriz_confusao.png"
    fig.savefig(caminho, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return caminho


# CV 5-fold estratificada no treino. Usa os dados brutos + pipeline para refazer a
# padronização em cada fold; com o treino.csv haveria vazamento entre os folds.
def validacao_cruzada(algoritmo, limiar_correlacao=0.90):
    from src.dados import carregar_dados_brutos, preparar_dados
    from src.preprocessamento import criar_preprocessador, dividir_treino_validacao_teste

    X, y = preparar_dados(carregar_dados_brutos())
    # mesma divisão do notebook 02 (seed 42), logo o mesmo treino do treino.csv
    X_treino, _, _, y_treino, _, _ = dividir_treino_validacao_teste(X, y, seed=SEED)
    pipeline = Pipeline([
        ("preprocessamento", criar_preprocessador(limiar_correlacao=limiar_correlacao)),
        ("modelo", clone(algoritmo)),
    ])
    r = cross_validate(pipeline, X_treino, y_treino,
                       cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED), scoring=METRICAS_CV)
    tabela = pd.DataFrame({m: r[f"test_{m}"] for m in METRICAS_CV}, index=[f"rodada {i}" for i in range(1, 6)])
    tabela.loc["média"] = tabela.mean()
    tabela.loc["desvio-padrão"] = tabela.iloc[:5].std(ddof=0)  # só as 5 rodadas, sem a linha da média
    return tabela


# Fluxo comum a todos os scripts: treina, avalia na validação, salva evidências e roda a CV
def executar(nome, arquivo, algoritmo):
    args = ler_argumentos()
    PASTA_RESULTADOS.mkdir(exist_ok=True)
    print("=" * 78)
    print(f"MODELO: {nome}")
    print("=" * 78)

    X_treino, y_treino, X_val, y_val = carregar_csvs()
    print(f"Treino: {len(y_treino)} exames ({y_treino.sum()} malignos) | "
          f"Validação: {len(y_val)} exames ({y_val.sum()} malignos) | Variáveis: {X_treino.shape[1]}\n")

    # clone() evita reaproveitar um modelo já treinado em outra chamada
    modelo = clone(algoritmo).fit(X_treino, y_treino)
    metricas = avaliar_modelo(modelo, X_val, y_val)

    print("Validação")
    for metrica, valor in metricas.items():
        texto = f"{valor:d}" if isinstance(valor, int) else f"{valor:.3f}"
        print(f"   {metrica:<18}{texto:>8}")
    print()

    tabela_metricas({nome: metricas}).to_csv(PASTA_RESULTADOS / f"{arquivo}_metricas_validacao.csv")
    figura = salvar_matriz_confusao(modelo, X_val, y_val, nome, arquivo)
    print(f"Matriz de confusão: {figura.relative_to(RAIZ)}\n")

    if not args.sem_cv:
        cv = validacao_cruzada(algoritmo)
        print("Validação cruzada 5-fold (treino)")
        print(cv.to_string())
        cv.to_csv(PASTA_RESULTADOS / f"{arquivo}_validacao_cruzada.csv")
    return metricas
