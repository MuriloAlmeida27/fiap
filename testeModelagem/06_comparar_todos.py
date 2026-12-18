"""Executa os cinco modelos e o baseline e monta a tabela comparativa (validação)."""
import sys

from comum import PASTA_RESULTADOS, SEED, avaliar_modelo, carregar_csvs, tabela_metricas
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

ALGORITMOS = {
    "Baseline (sempre benigno)": DummyClassifier(strategy="most_frequent"),
    "Regressão Logística": LogisticRegression(max_iter=5000, random_state=SEED),
    "KNN": KNeighborsClassifier(),
    "Árvore de Decisão": DecisionTreeClassifier(random_state=SEED),
    "Random Forest": RandomForestClassifier(random_state=SEED),
    "SVM": SVC(random_state=SEED),
}

X_treino, y_treino, X_val, y_val = carregar_csvs()
resultados = {nome: avaliar_modelo(alg.fit(X_treino, y_treino), X_val, y_val) for nome, alg in ALGORITMOS.items()}
tabela = tabela_metricas(resultados).sort_values(["falsos negativos", "falsos positivos"])

print("Comparação na VALIDAÇÃO (ordenada por malignos não detectados e depois por falsos alarmes)\n")
print(tabela.to_string())
PASTA_RESULTADOS.mkdir(exist_ok=True)
tabela.to_csv(PASTA_RESULTADOS / "06_comparacao_validacao.csv")
print(f"\nTabela salva em: testeModelagem/resultados/06_comparacao_validacao.csv")
