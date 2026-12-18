from comum import SEED, executar
from sklearn.ensemble import RandomForestClassifier

executar("Random Forest", "04_random_forest", RandomForestClassifier(n_estimators=100, random_state=SEED))
