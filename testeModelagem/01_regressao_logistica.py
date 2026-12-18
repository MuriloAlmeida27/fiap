from comum import SEED, executar
from sklearn.linear_model import LogisticRegression

executar("Regressão Logística", "01_regressao_logistica", LogisticRegression(max_iter=5000, random_state=SEED))
