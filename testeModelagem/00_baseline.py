"""Baseline: modelo ingênuo que sempre responde "benigno". Define o piso de desempenho."""
from comum import executar
from sklearn.dummy import DummyClassifier

executar(
    nome="Baseline (sempre benigno)",
    arquivo="00_baseline",
    algoritmo=DummyClassifier(strategy="most_frequent"),
    explicacao="""
Não olha para as medidas do tumor: sempre responde a classe mais comum do treino (benigno).
Serve de piso. Note como a accuracy parece razoável (~62%), embora o recall seja zero:
nenhum tumor maligno é detectado. Por isso a accuracy sozinha engana neste problema.
""",
)
