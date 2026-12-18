"""Árvore de Decisão: sequência de perguntas sobre as medidas."""
from comum import SEED, executar
from sklearn.tree import DecisionTreeClassifier

executar(
    nome="Árvore de Decisão",
    arquivo="03_arvore_decisao",
    algoritmo=DecisionTreeClassifier(random_state=SEED),
    explicacao="""
Divide os exames com perguntas do tipo "o perímetro é maior que X?" até chegar a grupos
homogêneos. É fácil de desenhar e explicar, mas sem limite de profundidade tende a decorar o
treino (overfitting). Observe os falsos positivos e a variação entre as rodadas da validação cruzada.
""",
)
