"""SVM: fronteira de maior margem entre as classes."""
from comum import SEED, executar
from sklearn.svm import SVC

executar(
    nome="SVM (kernel RBF)",
    arquivo="05_svm",
    algoritmo=SVC(kernel="rbf", random_state=SEED),
    explicacao="""
Procura a fronteira que separa malignos e benignos com a maior distância (margem) possível
até os exames mais próximos dela. O kernel RBF permite fronteiras curvas. Costuma ir muito
bem em bases pequenas e padronizadas. A ROC-AUC usa a distância até a fronteira como pontuação.
""",
)
