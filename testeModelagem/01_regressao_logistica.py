from comum import SEED, executar
from sklearn.linear_model import LogisticRegression

# max_iter maior que o padrão (100) para o solver convergir sem aviso
executar("Regressão Logística", "01_regressao_logistica", LogisticRegression(max_iter=5000, random_state=SEED))
