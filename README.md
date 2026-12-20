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

## Como executar (ambiente local)

Requisitos: Python 3.10 ou superior.

```bash
python -m pip install -r requirements.txt
jupyter notebook notebooks/01_eda_cancer_mama.ipynb
```

Scripts de modelagem (a partir da raiz do repositório), com os CSVs em `dados/processados/`:

```bash
python testeModelagem/06_comparar_todos.py
python testeModelagem/01_regressao_logistica.py --sem-cv   # sem validação cruzada (não acessa o Kaggle)
```

Os dados são baixados automaticamente pelo `kagglehub` na primeira execução e ficam em cache local.
Em redes corporativas com inspeção de SSL, a biblioteca `truststore` (incluída nos requisitos) faz o Python
utilizar os certificados confiáveis do sistema operacional.

## Execução com Docker

Esta seção descreve somente o fluxo via `Dockerfile` na raiz do projeto. A imagem já inclui dependências,
código-fonte e os arquivos em `dados/processados/`, suficientes para treinar e comparar modelos sem baixar o
dataset do Kaggle.

**Requisito:** [Docker](https://docs.docker.com/get-docker/) instalado.

### Construir a imagem

Na raiz do repositório:

```bash
docker build -t fiap-cancer-mama .
```

### Comando padrão (comparação dos modelos)

O `CMD` da imagem executa a tabela comparativa na validação:

```bash
docker run --rm fiap-cancer-mama
```

Saída esperada: métricas no terminal (recall, F1, falsos negativos, etc.) dos seis cenários em
`testeModelagem/06_comparar_todos.py`.

### Executar um script específico

Substitua o comando padrão informando o script desejado:

```bash
docker run --rm fiap-cancer-mama python testeModelagem/01_regressao_logistica.py --sem-cv
docker run --rm fiap-cancer-mama python testeModelagem/05_svm.py --sem-cv
```

Use `--sem-cv` quando não quiser validação cruzada (evita download do Kaggle dentro do container).
Sem essa flag, o script refaz o pré-processamento a partir dos dados brutos e precisa de rede; em ambientes
restritos, prefira `--sem-cv` ou monte o cache do `kagglehub` do host (ver abaixo).

### Salvar gráficos e CSVs de resultados no host

Por padrão, arquivos gravados em `testeModelagem/resultados/` ficam só dentro do container. Para persistir no
diretório do projeto:

```bash
docker run --rm \
  -v "$(pwd)/testeModelagem/resultados:/app/testeModelagem/resultados" \
  fiap-cancer-mama python testeModelagem/01_regressao_logistica.py --sem-cv
```

### Jupyter Notebook no container

Para abrir os notebooks (`notebooks/`) pelo navegador:

```bash
docker run --rm -p 8888:8888 fiap-cancer-mama \
  jupyter notebook --ip=0.0.0.0 --port=8888 --no-browser --allow-root
```

Acesse a URL com token exibida no log do container (por exemplo `http://127.0.0.1:8888/?token=...`).
Os notebooks de EDA e pré-processamento podem baixar o dataset via `kagglehub` na primeira execução; é necessário
acesso à internet no container.

### Validação cruzada com cache do Kaggle (opcional)

Se quiser rodar scripts **sem** `--sem-cv` e reutilizar o cache de datasets já baixado na máquina host:

```bash
docker run --rm \
  -v "${HOME}/.cache/kagglehub:/root/.cache/kagglehub" \
  fiap-cancer-mama python testeModelagem/04_random_forest.py
```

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
   Regressão Logística e SVM seguem para o ajuste fino.
