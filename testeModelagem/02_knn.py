"""KNN: classifica pelo diagnóstico dos exames mais parecidos."""
from comum import executar
from sklearn.neighbors import KNeighborsClassifier

executar(
    nome="KNN (k = 5)",
    arquivo="02_knn",
    algoritmo=KNeighborsClassifier(n_neighbors=5),
    explicacao="""
Para um exame novo, procura os 5 exames de treino mais parecidos (menor distância entre as
medidas) e adota o diagnóstico da maioria. Não supõe nenhuma forma para a fronteira entre as
classes, mas depende de os dados estarem padronizados (o que já foi feito no notebook 02).
""",
)
