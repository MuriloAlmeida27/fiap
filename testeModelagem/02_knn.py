from comum import executar
from sklearn.neighbors import KNeighborsClassifier

executar("KNN (k = 5)", "02_knn", KNeighborsClassifier(n_neighbors=5))
