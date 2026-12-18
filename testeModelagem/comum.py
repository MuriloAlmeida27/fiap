"""
Funções compartilhadas pelos scripts de teste de cada modelo.

Cada script (01_..., 02_..., etc.) treina UM método e gera as evidências:
1. métricas na validação (treino.csv -> validacao.csv);
2. matriz de confusão salva em testeModelagem/resultados/;
3. validação cruzada 5-fold no treino (a partir dos dados originais, com o pipeline,
   para não haver vazamento de dados). Use --sem-cv para pular esta parte.
"""

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # salva as figuras sem abrir janelas
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline

PASTA_TESTES = Path(__file__).resolve().parent
RAIZ = PASTA_TESTES.parent
sys.path.insert(0, str(RAIZ))

from src.modelagem import avaliar_modelo, ler_conjunto, tabela_metricas  # noqa: E402
from src.preprocessamento import SEED  # noqa: E402

PASTA_DADOS = RAIZ / "dados" / "processados"
PASTA_RESULTADOS = PASTA_TESTES / "resultados"
pd.set_option("display.float_format", "{:.3f}".format)
pd.set_option("display.width", 160)


def ler_argumentos():
    parser = argparse.ArgumentParser(description="Treina e avalia um modelo de classificação.")
    parser.add_argument("--sem-cv", action="store_true",
                        help="não executa a validação cruzada (dispensa o download do Kaggle)")
    return parser.parse_args()


def carregar_csvs():
    """Lê treino e validação já processados (dados/processados/)."""
    X_treino, y_treino = ler_conjunto(PASTA_DADOS, "treino")
    X_val, y_val = ler_conjunto(PASTA_DADOS, "validacao")
    return X_treino, y_treino, X_val, y_val


def salvar_matriz_confusao(modelo, X_val, y_val, nome: str, arquivo: str) -> Path:
    PASTA_RESULTADOS.mkdir(exist_ok=True)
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


def validacao_cruzada(algoritmo, limiar_correlacao=0.90) -> pd.DataFrame:
    """Validação cruzada estratificada 5-fold no treino, com o pré-processamento dentro do pipeline.

    Parte dos dados originais (kagglehub) e refaz a mesma divisão do notebook 02, para que a
    padronização seja reaprendida a cada rodada (sem vazamento).
    """
    from src.dados import carregar_dados_brutos, preparar_dados
    from src.preprocessamento import criar_preprocessador, dividir_treino_validacao_teste

    X, y = preparar_dados(carregar_dados_brutos())
    X_treino, _, _, y_treino, _, _ = dividir_treino_validacao_teste(X, y, seed=SEED)
    pipeline = Pipeline([
        ("preprocessamento", criar_preprocessador(limiar_correlacao=limiar_correlacao)),
        ("modelo", clone(algoritmo)),
    ])
    metricas = {"recall": "recall", "F1": "f1", "precisão": "precision", "accuracy": "accuracy", "ROC-AUC": "roc_auc"}
    r = cross_validate(pipeline, X_treino, y_treino,
                       cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED), scoring=metricas)
    tabela = pd.DataFrame({m: r[f"test_{m}"] for m in metricas}, index=[f"rodada {i}" for i in range(1, 6)])
    tabela.loc["média"] = tabela.mean()
    tabela.loc["desvio-padrão"] = tabela.iloc[:5].std(ddof=0)
    return tabela


def executar(nome: str, arquivo: str, algoritmo, explicacao: str) -> dict:
    """Roteiro padrão de teste de um modelo. Imprime e salva as evidências."""
    args = ler_argumentos()
    print("=" * 78)
    print(f"MODELO: {nome}")
    print("=" * 78)
    print(explicacao.strip(), "\n")

    X_treino, y_treino, X_val, y_val = carregar_csvs()
    print(f"Treino: {len(y_treino)} exames ({y_treino.sum()} malignos) | "
          f"Validação: {len(y_val)} exames ({y_val.sum()} malignos) | Variáveis: {X_treino.shape[1]}\n")

    modelo = clone(algoritmo).fit(X_treino, y_treino)  # aprende SOMENTE com o treino
    metricas = avaliar_modelo(modelo, X_val, y_val)
    tabela = tabela_metricas({nome: metricas})

    print("1) Desempenho na VALIDAÇÃO (exames que o modelo nunca viu)")
    for metrica, valor in metricas.items():
        texto = f"{valor:d}" if isinstance(valor, int) else f"{valor:.3f}"
        print(f"   {metrica:<18}{texto:>8}")
    print()
    print(f"   -> Dos {y_val.sum()} tumores malignos, o modelo detectou {y_val.sum() - metricas['falsos negativos']} "
          f"e deixou passar {metricas['falsos negativos']}.")
    print(f"   -> Dos {len(y_val) - y_val.sum()} benignos, {metricas['falsos positivos']} foram apontados como malignos "
          f"(alarmes falsos).\n")

    PASTA_RESULTADOS.mkdir(exist_ok=True)
    figura = salvar_matriz_confusao(modelo, X_val, y_val, nome, arquivo)
    tabela.to_csv(PASTA_RESULTADOS / f"{arquivo}_metricas_validacao.csv")
    print(f"2) Matriz de confusão salva em: {figura.relative_to(RAIZ)}\n")

    if args.sem_cv:
        print("3) Validação cruzada: pulada (--sem-cv).")
    else:
        print("3) Validação cruzada 5-fold no treino (estabilidade do modelo)")
        cv = validacao_cruzada(algoritmo)
        print(cv.to_string(), "\n")
        cv.to_csv(PASTA_RESULTADOS / f"{arquivo}_validacao_cruzada.csv")
        print(f"   -> Recall médio: {cv.loc['média', 'recall']:.1%} "
              f"(± {cv.loc['desvio-padrão', 'recall']:.1%} entre as rodadas).")
    return metricas
