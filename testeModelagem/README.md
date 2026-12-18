# testeModelagem

| Script | Modelo |
|---|---|
| `00_baseline.py` | Baseline (`DummyClassifier`, `most_frequent`) |
| `01_regressao_logistica.py` | Regressão Logística |
| `02_knn.py` | KNN (k = 5) |
| `03_arvore_decisao.py` | Árvore de Decisão |
| `04_random_forest.py` | Random Forest |
| `05_svm.py` | SVM (kernel RBF) |
| `06_comparar_todos.py` | Tabela comparativa |
| `07_ajuste_fino.py` | Busca de hiperparâmetros (Regressão Logística e SVM) e limiar de decisão |
| `08_teste_final.py` | Avaliação única no teste, coeficientes, permutação e SHAP; salva `modelos/modelo_final.joblib` |

Execução, a partir da raiz do repositório:

```bash
python testeModelagem/01_regressao_logistica.py
python testeModelagem/01_regressao_logistica.py --sem-cv   # sem validação cruzada (não acessa o Kaggle)
```

Saídas em `testeModelagem/resultados/`. Explicação dos métodos e dos resultados: [RELATORIO.md](RELATORIO.md).
