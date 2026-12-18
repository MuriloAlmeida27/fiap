"""
Funções de apoio à modelagem (notebook 03_modelagem.ipynb).

Convenção: classe positiva = 1 = maligno. Todas as métricas abaixo são calculadas
do ponto de vista da detecção de tumores malignos.
"""

from pathlib import Path

import pandas as pd
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score,
)

COLUNA_ALVO = "maligno"


def ler_conjunto(pasta: Path, nome: str) -> tuple[pd.DataFrame, pd.Series]:
    """Lê um dos CSVs de `dados/processados/` (treino, validacao ou teste).

    Devolve as features (já padronizadas no notebook 02) e o alvo (1 = maligno, 0 = benigno).
    """
    dados = pd.read_csv(Path(pasta) / f"{nome}.csv")
    return dados.drop(columns=COLUNA_ALVO), dados[COLUNA_ALVO]


def calcular_metricas(y_real, y_previsto, prob_maligno=None) -> dict:
    """Calcula as métricas de classificação usadas no projeto.

    - accuracy: proporção de acertos no total;
    - recall (sensibilidade): dos tumores malignos, quantos o modelo encontrou;
    - precisão: dos exames que o modelo chamou de malignos, quantos realmente eram;
    - F1: média harmônica entre precisão e recall;
    - especificidade: dos tumores benignos, quantos o modelo reconheceu como benignos;
    - ROC-AUC: capacidade de ordenar malignos acima de benignos (precisa das probabilidades);
    - falsos negativos: malignos classificados como benignos (o erro mais grave).
    """
    vn, fp, fn, vp = confusion_matrix(y_real, y_previsto, labels=[0, 1]).ravel()
    metricas = {
        "accuracy": accuracy_score(y_real, y_previsto),
        "recall": recall_score(y_real, y_previsto, zero_division=0),
        "precisão": precision_score(y_real, y_previsto, zero_division=0),
        "F1": f1_score(y_real, y_previsto, zero_division=0),
        "especificidade": vn / (vn + fp) if (vn + fp) else 0.0,
        "ROC-AUC": roc_auc_score(y_real, prob_maligno) if prob_maligno is not None else float("nan"),
        "falsos negativos": int(fn),
        "falsos positivos": int(fp),
    }
    return metricas


def avaliar_modelo(modelo, X, y) -> dict:
    """Aplica um modelo já treinado em (X, y) e devolve as métricas de `calcular_metricas`."""
    y_previsto = modelo.predict(X)
    return calcular_metricas(y, y_previsto, pontuacao_maligno(modelo, X))


def pontuacao_maligno(modelo, X):
    """Pontuação de malignidade usada na ROC-AUC.

    Usa a probabilidade (`predict_proba`) quando o modelo a oferece. O SVM, por padrão, não
    calcula probabilidades; nesse caso usamos a distância até a fronteira (`decision_function`),
    que ordena os exames da mesma forma e é suficiente para a ROC-AUC.
    """
    if hasattr(modelo, "predict_proba"):
        return modelo.predict_proba(X)[:, 1]
    if hasattr(modelo, "decision_function"):
        return modelo.decision_function(X)
    return None


def tabela_metricas(resultados: dict[str, dict]) -> pd.DataFrame:
    """Converte {nome do modelo: métricas} em uma tabela (uma linha por modelo)."""
    tabela = pd.DataFrame(resultados).T
    contagens = ["falsos negativos", "falsos positivos"]
    return tabela.astype({c: int for c in contagens})
