from comum import SEED, executar
from sklearn.svm import SVC

executar("SVM (kernel RBF)", "05_svm", SVC(kernel="rbf", random_state=SEED))
