"""Regressão Logística: modelo linear e interpretável."""
from comum import SEED, executar
from sklearn.linear_model import LogisticRegression

executar(
    nome="Regressão Logística",
    arquivo="01_regressao_logistica",
    algoritmo=LogisticRegression(max_iter=5000, random_state=SEED),
    explicacao="""
Faz uma soma ponderada das medidas do tumor e converte o resultado em uma probabilidade de
malignidade (função sigmoide). Cada variável recebe um peso, o que torna o modelo fácil de
interpretar. É a referência clássica em estudos clínicos.
""",
)
