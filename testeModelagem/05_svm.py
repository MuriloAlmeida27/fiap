from comum import SEED, executar
from sklearn.svm import SVC

# Kernel RBF; sem probability=True, a ROC-AUC usa decision_function
executar("SVM (kernel RBF)", "05_svm", SVC(kernel="rbf", random_state=SEED))
