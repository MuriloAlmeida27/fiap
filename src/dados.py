"""
Carregamento e preparação básica do dataset Breast Cancer Wisconsin (Diagnostic).

Fonte: Kaggle - uciml/breast-cancer-wisconsin-data (arquivo data.csv).
O download é feito via kagglehub, conforme o código disponibilizado pelo próprio Kaggle.
"""

import warnings

import pandas as pd

DATASET_KAGGLE = "uciml/breast-cancer-wisconsin-data"
ARQUIVO = "data.csv"

# Colunas sem valor preditivo: identificador do exame e coluna vazia gerada por
# um separador extra no final de cada linha do CSV.
COLUNAS_INUTEIS = ["id", "Unnamed: 32"]
COLUNA_ALVO = "diagnosis"


def _habilitar_certificados_do_sistema() -> None:
    """Usa o repositório de certificados do sistema operacional (quando disponível).

    Em redes corporativas com inspeção de SSL, o Python pode não reconhecer o
    certificado da empresa e falhar com CERTIFICATE_VERIFY_FAILED. A biblioteca
    `truststore` resolve isso usando os certificados confiáveis do Windows/macOS.
    """
    try:
        import truststore

        truststore.inject_into_ssl()
    except ImportError:
        pass


def carregar_dados_brutos() -> pd.DataFrame:
    """Baixa (ou reutiliza do cache local) o CSV do Kaggle e retorna um DataFrame."""
    _habilitar_certificados_do_sistema()

    import kagglehub
    from kagglehub import KaggleDatasetAdapter

    # Versões recentes do kagglehub recomendam dataset_load(); load_dataset() é o
    # nome usado no snippet do Kaggle e segue funcionando nas versões anteriores.
    carregar = getattr(kagglehub, "dataset_load", None) or kagglehub.load_dataset
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        return carregar(KaggleDatasetAdapter.PANDAS, DATASET_KAGGLE, ARQUIVO)


def preparar_dados(df_bruto: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Remove colunas inúteis e separa features (X) e alvo (y: 1 = maligno, 0 = benigno)."""
    df = df_bruto.drop(columns=[c for c in COLUNAS_INUTEIS if c in df_bruto.columns])
    y = (df[COLUNA_ALVO] == "M").astype(int).rename("maligno")
    X = df.drop(columns=[COLUNA_ALVO])
    return X, y
