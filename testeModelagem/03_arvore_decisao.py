from comum import SEED, executar
from sklearn.tree import DecisionTreeClassifier

executar("Árvore de Decisão", "03_arvore_decisao", DecisionTreeClassifier(random_state=SEED))
