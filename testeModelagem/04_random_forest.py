"""Random Forest: conjunto de árvores que votam juntas."""
from comum import SEED, executar
from sklearn.ensemble import RandomForestClassifier

executar(
    nome="Random Forest",
    arquivo="04_random_forest",
    algoritmo=RandomForestClassifier(n_estimators=100, random_state=SEED),
    explicacao="""
Treina 100 árvores, cada uma com uma amostra diferente dos exames e das variáveis, e decide
pela votação. Isso corrige a instabilidade de uma árvore única e permite medir a importância
de cada variável.
""",
)
