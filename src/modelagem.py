"""
Funções de apoio à modelagem (notebook 03_modelagem.ipynb).

Convenção: classe positiva = 1 = maligno. Todas as métricas abaixo são calculadas
do ponto de vista da detecção de tumores malignos.
"""

import pandas as pd
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score,
)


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
    prob = modelo.predict_proba(X)[:, 1] if hasattr(modelo, "predict_proba") else None
    return calcular_metricas(y, y_previsto, prob)


def tabela_metricas(resultados: dict[str, dict]) -> pd.DataFrame:
    """Converte {nome do modelo: métricas} em uma tabela (uma linha por modelo)."""
    tabela = pd.DataFrame(resultados).T
    contagens = ["falsos negativos", "falsos positivos"]
    return tabela.astype({c: int for c in contagens})
