# Testes de cada método de classificação

Um script por modelo, para executar e mostrar as evidências (por exemplo, na reunião do grupo).
Todos usam os dados prontos de `dados/processados/` (treino → validação). O teste (`teste.csv`)
**não** é usado aqui: ele fica reservado para a avaliação final do modelo escolhido.

| Script | Modelo |
|---|---|
| `00_baseline.py` | Baseline ingênuo (sempre "benigno"), o piso de desempenho |
| `01_regressao_logistica.py` | Regressão Logística |
| `02_knn.py` | KNN (k = 5) |
| `03_arvore_decisao.py` | Árvore de Decisão |
| `04_random_forest.py` | Random Forest |
| `05_svm.py` | SVM (kernel RBF) |
| `06_comparar_todos.py` | Tabela comparativa de todos os modelos |

## Como executar

A partir da raiz do repositório (`posTech`), com as dependências do `requirements.txt` instaladas:

```bash
python testeModelagem/01_regressao_logistica.py
```

Cada script imprime:

1. as métricas na validação (accuracy, recall, precisão, F1, especificidade, ROC-AUC e os erros);
2. o caminho da matriz de confusão salva;
3. a validação cruzada 5-fold no treino, rodada a rodada.

A validação cruzada parte dos dados originais (download via `kagglehub`, com cache local). Para executar
só com os CSVs, sem acessar o Kaggle, acrescente `--sem-cv`:

```bash
python testeModelagem/03_arvore_decisao.py --sem-cv
```

As evidências (PNG e CSV) ficam em `testeModelagem/resultados/`.

## Métrica principal

O **recall da classe maligna**: dos tumores malignos, quantos o modelo detectou. Um falso negativo
(câncer classificado como benigno) é o erro mais grave. F1 e precisão são acompanhados para que o recall
não seja obtido à custa de alarmes falsos em excesso. A justificativa completa está na seção 1 de
`notebooks/03_modelagem.ipynb`.
