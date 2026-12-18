from comum import SEED, executar
from sklearn.ensemble import RandomForestClassifier

# 100 árvores, cada uma com amostra bootstrap dos exames e subconjunto das variáveis
executar("Random Forest", "04_random_forest", RandomForestClassifier(n_estimators=100, random_state=SEED))
