from comum import SEED, executar
from sklearn.tree import DecisionTreeClassifier

# Sem limite de profundidade (padrão), por isso tende a overfitting
executar("Árvore de Decisão", "03_arvore_decisao", DecisionTreeClassifier(random_state=SEED))
