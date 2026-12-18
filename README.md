# Tech Challenge – Fase 1 (Pós Tech FIAP)

Classificação de tumores de mama como **malignos** ou **benignos** com Machine Learning, a partir do dataset
[Breast Cancer Wisconsin (Diagnostic)](https://www.kaggle.com/datasets/uciml/breast-cancer-wisconsin-data).

## Estrutura

```
├── dados/
│   └── processados/               # Treino, validação e teste prontos para a modelagem (CSV)
├── notebooks/
│   ├── 01_eda_cancer_mama.ipynb   # Análise exploratória dos dados (EDA)
│   ├── 02_preprocessamento.ipynb  # Pipeline de pré-processamento
│   └── 03_modelagem.ipynb         # Treino, comparação e avaliação dos modelos
├── reports/
│   └── figuras/                   # Gráficos gerados pelo notebook (para a apresentação)
├── src/
│   ├── dados.py                   # Carregamento via kagglehub e preparação básica
│   ├── preprocessamento.py        # Qualidade, divisão treino/validação/teste e pipeline
│   └── modelagem.py               # Leitura dos CSVs processados e métricas de avaliação
├── testeModelagem/                # Um script Python por modelo, para gerar as evidências
└── requirements.txt
```

## Como executar

```bash
python -m pip install -r requirements.txt
jupyter notebook notebooks/01_eda_cancer_mama.ipynb
```

Os dados são baixados automaticamente pelo `kagglehub` na primeira execução e ficam em cache local.
Em redes corporativas com inspeção de SSL, a biblioteca `truststore` (incluída nos requisitos) faz o Python
utilizar os certificados confiáveis do sistema operacional.

## Etapas

1. **Análise exploratória (concluída):** qualidade dos dados, balanceamento, distribuições, correlação,
   multicolinearidade, ranking de relevância das variáveis e PCA 2D. As conclusões estão na seção 9 do notebook.
2. **Pré-processamento (concluído):** remoção de `id` e `Unnamed: 32`, codificação do alvo (M = 1, B = 0),
   verificação de qualidade, divisão estratificada 60/20/20 antes de qualquer ajuste, remoção de variáveis
   redundantes (|r| ≥ 0,90, aprendida só no treino) e `Pipeline` + `ColumnTransformer` com `StandardScaler`.
   Os dados prontos para a modelagem estão em `dados/processados/`.
3. **Modelagem (em andamento):** a partir de `dados/processados/`. Métrica principal: *recall* da classe maligna,
   com F1 e precisão de apoio; baseline "sempre benigno" (accuracy de 62%, recall 0). Cinco modelos comparados
   (Regressão Logística, KNN, Árvore de Decisão, Random Forest e SVM) na validação e com validação cruzada 5-fold;
   ajuste fino com `GridSearchCV` e limiar de decisão. Modelo final: Regressão Logística (`C = 0,1`,
   `class_weight = "balanced"`, 30 variáveis, limiar 0,378), com recall de 97,7% na validação.
   **Teste (avaliação única):** recall de 97,6% (41 de 42 malignos), F1 de 0,93 e ROC-AUC de 0,997.
   Interpretação com coeficientes, importância por permutação e SHAP.
