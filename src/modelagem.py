from pathlib import Path

import pandas as pd
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score,
)

COLUNA_ALVO = "maligno"


def ler_conjunto(pasta: Path, nome: str) -> tuple[pd.DataFrame, pd.Series]:
    dados = pd.read_csv(Path(pasta) / f"{nome}.csv")
    return dados.drop(columns=COLUNA_ALVO), dados[COLUNA_ALVO]


def calcular_metricas(y_real, y_previsto, pontuacao=None) -> dict:
    vn, fp, fn, vp = confusion_matrix(y_real, y_previsto, labels=[0, 1]).ravel()
    return {
        "accuracy": accuracy_score(y_real, y_previsto),
        "recall": recall_score(y_real, y_previsto, zero_division=0),
        "precisão": precision_score(y_real, y_previsto, zero_division=0),
        "F1": f1_score(y_real, y_previsto, zero_division=0),
        "especificidade": vn / (vn + fp) if (vn + fp) else 0.0,
        "ROC-AUC": roc_auc_score(y_real, pontuacao) if pontuacao is not None else float("nan"),
        "falsos negativos": int(fn),
        "falsos positivos": int(fp),
    }


def pontuacao_maligno(modelo, X):
    if hasattr(modelo, "predict_proba"):
        return modelo.predict_proba(X)[:, 1]
    if hasattr(modelo, "decision_function"):
        return modelo.decision_function(X)
    return None


def avaliar_modelo(modelo, X, y) -> dict:
    return calcular_metricas(y, modelo.predict(X), pontuacao_maligno(modelo, X))


def tabela_metricas(resultados: dict[str, dict]) -> pd.DataFrame:
    tabela = pd.DataFrame(resultados).T
    return tabela.astype({"falsos negativos": int, "falsos positivos": int})
