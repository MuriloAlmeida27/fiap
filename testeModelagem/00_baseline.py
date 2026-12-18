from comum import executar
from sklearn.dummy import DummyClassifier

executar("Baseline (sempre benigno)", "00_baseline", DummyClassifier(strategy="most_frequent"))
