# Dados prontos para a modelagem

Arquivos gerados pelo notebook `notebooks/02_preprocessamento.ipynb` (seção 7). Não devem ser editados à mão:
para atualizá-los, basta executar o notebook novamente.

| Arquivo | Exames | Malignos | Para que serve |
|---|---|---|---|
| `treino.csv` | 341 | 127 | Ensinar o modelo |
| `validacao.csv` | 114 | 43 | Comparar modelos e ajustar parâmetros |
| `teste.csv` | 114 | 42 | Avaliar o modelo escolhido, uma única vez, no final |

- Cada linha é um exame.
- As 21 primeiras colunas são as medidas mantidas, já padronizadas com a média e o desvio-padrão do treino.
  Zero significa "igual à média do treino", e não ausência de valor.
- A última coluna, `maligno`, é o diagnóstico: 1 = maligno, 0 = benigno.

Para validação cruzada, use `criar_preprocessador()` (em `src/preprocessamento.py`) com os dados originais,
para que a padronização seja refeita em cada divisão.

Fonte dos dados originais: [Breast Cancer Wisconsin (Diagnostic)](https://www.kaggle.com/datasets/uciml/breast-cancer-wisconsin-data).
