from comum import executar
from sklearn.neighbors import KNeighborsClassifier

# Vota entre os 5 vizinhos mais próximos (distância euclidiana nos dados padronizados)
executar("KNN (k = 5)", "02_knn", KNeighborsClassifier(n_neighbors=5))
