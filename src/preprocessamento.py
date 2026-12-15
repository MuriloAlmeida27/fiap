"""
Pré-processamento do dataset Breast Cancer Wisconsin (Diagnostic).

Este módulo reúne as etapas usadas no notebook 02_preprocessamento.ipynb:

1. verificação de qualidade (ausentes e inconsistências);
2. divisão estratificada em treino, validação e teste;
3. remoção de variáveis redundantes (correlação alta), aprendida só no treino;
4. pipeline do scikit-learn com ColumnTransformer + StandardScaler;
5. gravação dos dados prontos para modelagem em CSV.

Regra geral: tudo que "aprende" alguma coisa com os dados (médias, desvios, quais colunas
remover) é ajustado SOMENTE no conjunto de treino, para evitar vazamento de dados.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
CARACTERISTICAS = [
    "radius", "texture", "perimeter", "area", "smoothness",
    "compactness", "concavity", "concave points", "symmetry", "fractal_dimension",
]


# ---------------------------------------------------------------------------
# 1. Verificação de qualidade
# ---------------------------------------------------------------------------
def verificar_qualidade(X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    """Executa as checagens de qualidade e devolve uma tabela com o resultado de cada uma.

    Além de ausentes e duplicatas, verifica regras do próprio domínio:
    - nenhuma medida pode ser negativa (são tamanhos, áreas, proporções);
    - o valor "_worst" (média dos 3 maiores núcleos) não pode ser menor que o "_mean"
      (média de todos os núcleos) da mesma característica.
    """
    negativos = int((X < 0).sum().sum())
    worst_menor_que_mean = int(sum(
        (X[f"{c}_worst"] < X[f"{c}_mean"]).sum() for c in CARACTERISTICAS
    ))
    checagens = {
        "Valores ausentes nas features": int(X.isna().sum().sum()),
        "Valores ausentes no alvo": int(y.isna().sum()),
        "Linhas duplicadas": int(X.duplicated().sum()),
        "Colunas não numéricas": int((~X.dtypes.apply(pd.api.types.is_numeric_dtype)).sum()),
        "Valores negativos": negativos,
        "Casos com _worst < _mean": worst_menor_que_mean,
        "Rótulos fora de {0, 1}": int((~y.isin([0, 1])).sum()),
    }
    tabela = pd.DataFrame({"ocorrências": checagens})
    tabela["situação"] = np.where(tabela["ocorrências"] == 0, "OK", "VERIFICAR")
    return tabela


# ---------------------------------------------------------------------------
# 2. Divisão treino / validação / teste
# ---------------------------------------------------------------------------
def dividir_treino_validacao_teste(
    X: pd.DataFrame,
    y: pd.Series,
    proporcao_validacao: float = 0.20,
    proporcao_teste: float = 0.20,
    seed: int = SEED,
):
    """Divide os dados em treino, validação e teste, de forma estratificada.

    A divisão é feita em duas etapas:
    1. separa o teste (ex.: 20% do total);
    2. do que sobrou, separa a validação de modo que ela também seja 20% do total.

    `stratify=y` garante que a proporção de malignos/benignos seja a mesma nos três conjuntos.
    Retorna X_treino, X_val, X_teste, y_treino, y_val, y_teste.
    """
    X_resto, X_teste, y_resto, y_teste = train_test_split(
        X, y, test_size=proporcao_teste, stratify=y, random_state=seed
    )
    # Ex.: 0,20 / 0,80 = 0,25 do restante => 20% do total
    proporcao_val_no_resto = proporcao_validacao / (1 - proporcao_teste)
    X_treino, X_val, y_treino, y_val = train_test_split(
        X_resto, y_resto, test_size=proporcao_val_no_resto, stratify=y_resto, random_state=seed
    )
    return X_treino, X_val, X_teste, y_treino, y_val, y_teste


# ---------------------------------------------------------------------------
# 3. Remoção de redundâncias por correlação
# ---------------------------------------------------------------------------
def pares_correlacionados(X: pd.DataFrame, limiar: float = 0.90) -> pd.DataFrame:
    """Lista os pares de variáveis com |correlação de Pearson| >= limiar."""
    corr = X.corr()
    triangulo = corr.where(np.triu(np.ones_like(corr, dtype=bool), k=1))
    pares = triangulo.stack().rename("r").reset_index()
    pares.columns = ["variável A", "variável B", "r"]
    return (pares[pares["r"].abs() >= limiar]
            .sort_values("r", key=abs, ascending=False)
            .reset_index(drop=True))


class RemovedorDeRedundancia(BaseEstimator, TransformerMixin):
    """Remove variáveis muito correlacionadas entre si, mantendo a mais informativa de cada grupo.

    Como funciona (no `fit`, usando apenas os dados de treino):
    1. ordena as variáveis pela |correlação| com o alvo (da mais para a menos relacionada);
    2. percorre essa lista e mantém uma variável apenas se a |correlação| dela com todas as já
       mantidas for menor que o `limiar`;
    3. as demais são marcadas para remoção.

    No `transform`, apenas descarta as colunas marcadas, sem recalcular nada.
    Com `limiar=None`, o passo não remove nenhuma coluna (útil para comparar as duas versões).
    """

    def __init__(self, limiar: float | None = 0.90):
        self.limiar = limiar

    def fit(self, X: pd.DataFrame, y: pd.Series):
        X = pd.DataFrame(X)
        self.feature_names_in_ = np.array(X.columns)
        if self.limiar is None:
            self.colunas_mantidas_ = list(X.columns)
            self.colunas_removidas_ = []
            return self

        corr_alvo = X.corrwith(pd.Series(np.asarray(y), index=X.index)).abs()
        corr = X.corr().abs()
        mantidas: list[str] = []
        for coluna in corr_alvo.sort_values(ascending=False).index:
            if all(corr.loc[coluna, m] < self.limiar for m in mantidas):
                mantidas.append(coluna)
        # Mantém a ordem original das colunas, para facilitar a leitura
        self.colunas_mantidas_ = [c for c in X.columns if c in mantidas]
        self.colunas_removidas_ = [c for c in X.columns if c not in mantidas]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame(X)[self.colunas_mantidas_]

    def get_feature_names_out(self, input_features=None):
        return np.array(self.colunas_mantidas_)


# ---------------------------------------------------------------------------
# 4. Pipeline de pré-processamento
# ---------------------------------------------------------------------------
def criar_preprocessador(limiar_correlacao: float | None = 0.90) -> Pipeline:
    """Monta o pipeline de pré-processamento (ainda sem modelo).

    Passos:
    - "redundancia": RemovedorDeRedundancia (use limiar_correlacao=None para desligar);
    - "padronizacao": ColumnTransformer que aplica StandardScaler a todas as colunas numéricas.

    O ColumnTransformer seleciona as colunas pelo tipo (numéricas) e não por nome, pois a lista
    de colunas depende do que o passo anterior manteve. Se no futuro surgir uma coluna
    categórica, basta acrescentar outro transformador a ele.
    """
    padronizacao = ColumnTransformer(
        transformers=[
            ("numericas", StandardScaler(), make_column_selector(dtype_include="number")),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    preprocessador = Pipeline(steps=[
        ("redundancia", RemovedorDeRedundancia(limiar=limiar_correlacao)),
        ("padronizacao", padronizacao),
    ])
    # Mantém a saída como DataFrame (com nomes de colunas), o que facilita a interpretação
    return preprocessador.set_output(transform="pandas")


# ---------------------------------------------------------------------------
# 5. Gravação dos dados prontos para modelagem
# ---------------------------------------------------------------------------
def salvar_dados_processados(
    conjuntos: dict[str, tuple[pd.DataFrame, pd.Series]], pasta: Path
) -> dict[str, Path]:
    """Grava um CSV por conjunto: features já processadas + alvo (`maligno`) na última coluna.

    `conjuntos` associa o nome do arquivo ao par (features, alvo), por exemplo
    {"treino": (Z_treino, y_treino)}. Devolve o caminho de cada arquivo gravado.
    """
    pasta = Path(pasta)
    pasta.mkdir(parents=True, exist_ok=True)
    caminhos = {}
    for nome, (features, alvo) in conjuntos.items():
        caminhos[nome] = pasta / f"{nome}.csv"
        features.assign(maligno=alvo).to_csv(caminhos[nome], index=False)
    return caminhos
