from comum import executar
from sklearn.dummy import DummyClassifier

# Sempre prevê a classe mais frequente do treino (benigno). Serve de piso para os demais.
executar("Baseline (sempre benigno)", "00_baseline", DummyClassifier(strategy="most_frequent"))
