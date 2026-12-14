# Guia passo a passo da Análise Exploratória (EDA)

**Tech Challenge – Fase 1 | Diagnóstico de câncer de mama (maligno × benigno)**

Este guia acompanha o notebook [`notebooks/01_eda_cancer_mama.ipynb`](../notebooks/01_eda_cancer_mama.ipynb) e explica, etapa por etapa:

- **Objetivo:** por que a etapa existe;
- **Código:** o trecho principal que foi executado;
- **Saída:** os resultados reais obtidos;
- **Como interpretar:** o que os números significam, em linguagem simples;
- **Fala sugerida:** um texto curto para usar na apresentação e no vídeo;
- **Perguntas prováveis:** perguntas que o grupo ou o professor podem fazer, com respostas.

> Todos os resultados foram obtidos com semente aleatória fixa (`SEED = 42`), o que garante que qualquer pessoa que execute o notebook obtenha os mesmos números.

---

## Sumário

0. [Visão geral: a lógica da análise](#0-visão-geral-a-lógica-da-análise)
1. [Configuração do ambiente](#etapa-1--configuração-do-ambiente)
2. [Carregamento dos dados via Kaggle](#etapa-2--carregamento-dos-dados-via-kaggle)
3. [Qualidade dos dados e colunas inúteis](#etapa-3--qualidade-dos-dados-e-colunas-inúteis)
4. [Balanceamento das classes](#etapa-4--balanceamento-das-classes)
5. [Estatísticas descritivas](#etapa-5--estatísticas-descritivas)
6. [Distribuições por diagnóstico e testes estatísticos](#etapa-6--distribuições-por-diagnóstico-e-testes-estatísticos)
7. [Correlação e multicolinearidade](#etapa-7--correlação-e-multicolinearidade)
8. [O padrão que a "máquina" encontra](#etapa-8--o-padrão-que-a-máquina-encontra)
9. [PCA: visualizando os dados em 2 dimensões](#etapa-9--pca-visualizando-os-dados-em-2-dimensões)
10. [Conclusões e roteiro para o vídeo](#10-conclusões-e-roteiro-para-o-vídeo)
11. [Glossário](#11-glossário)

---

## 0. Visão geral: a lógica da análise

A análise exploratória responde a uma pergunta central: **os dados contêm um padrão que permita distinguir um tumor maligno de um benigno?** Para chegar à resposta, a análise segue uma sequência lógica, em que cada etapa prepara a seguinte:

| # | Pergunta | Etapa |
|---|---|---|
| 1 | Os dados são confiáveis? Há algo a descartar? | Qualidade dos dados |
| 2 | Há exemplos suficientes de cada classe? | Balanceamento |
| 3 | Em que escala estão as variáveis? | Estatísticas descritivas |
| 4 | Quais variáveis diferem entre maligno e benigno? | Distribuições e testes |
| 5 | Existem variáveis repetindo a mesma informação? | Correlação e multicolinearidade |
| 6 | O que um algoritmo considera mais importante? | Ranking de relevância |
| 7 | Os grupos são separáveis visualmente? | PCA |

### Sobre o dataset

Cada linha representa um exame de **punção aspirativa por agulha fina (PAAF)** de um nódulo mamário. A partir da imagem digitalizada da lâmina, foram medidas **10 características dos núcleos das células**:

| Característica | O que mede |
|---|---|
| `radius` (raio) | distância média do centro até a borda do núcleo |
| `texture` (textura) | variação dos tons de cinza dentro do núcleo |
| `perimeter` (perímetro) | comprimento do contorno |
| `area` (área) | tamanho do núcleo |
| `smoothness` (suavidade) | variação local do raio (contorno liso × serrilhado) |
| `compactness` (compacidade) | perímetro² / área − 1 |
| `concavity` (concavidade) | profundidade das reentrâncias do contorno |
| `concave points` (pontos côncavos) | quantidade de reentrâncias do contorno |
| `symmetry` (simetria) | simetria do núcleo |
| `fractal_dimension` (dimensão fractal) | complexidade do contorno |

Cada característica aparece em **três versões**:

| Sufixo | Significado |
|---|---|
| `_mean` | média entre todos os núcleos da imagem |
| `_se` | erro padrão (o quanto os núcleos variam entre si) |
| `_worst` | média dos 3 maiores valores (os núcleos mais "anormais") |

São, portanto, **10 × 3 = 30 variáveis numéricas**, além do identificador (`id`) e do rótulo (`diagnosis`: **M** = maligno, **B** = benigno). O rótulo foi definido por diagnóstico médico confirmado, o que torna este um problema de **aprendizado supervisionado** de **classificação binária**.

> **Fala sugerida:** "Nosso dataset tem 569 exames de biópsia por agulha fina. De cada imagem, foram extraídas 10 medidas do núcleo das células, como tamanho e formato do contorno, em três versões: a média, a variação e o pior caso. São 30 variáveis, e cada exame já vem com o diagnóstico confirmado, maligno ou benigno. Antes de treinar qualquer modelo, investigamos se esses dados realmente carregam um padrão que diferencie os dois casos."

---

## Etapa 1 – Configuração do ambiente

### Objetivo
Importar as bibliotecas e definir parâmetros que garantem resultados reprodutíveis.

### Código
```python
import pandas as pd                      # manipulação de tabelas
import numpy as np                       # cálculos numéricos
import matplotlib.pyplot as plt          # gráficos
import seaborn as sns                    # gráficos estatísticos
from scipy import stats                  # testes estatísticos
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.outliers_influence import variance_inflation_factor

SEED = 42
CORES = {"Benigno": "#2a9d8f", "Maligno": "#e76f51"}
```

### Como interpretar
| Biblioteca | Papel na análise |
|---|---|
| **pandas / numpy** | leitura e manipulação dos dados |
| **matplotlib / seaborn** | visualizações |
| **scipy** | testes estatísticos (Mann-Whitney) |
| **scikit-learn** | modelos simples, informação mútua, padronização e PCA |
| **statsmodels** | cálculo do VIF (multicolinearidade) |

A **semente aleatória (`SEED = 42`)** fixa os sorteios internos dos algoritmos (por exemplo, a divisão dos dados na validação cruzada). Sem ela, cada execução produziria números ligeiramente diferentes.

### Perguntas prováveis
- **"Por que fixar a semente?"** Para garantir a **reprodutibilidade**: qualquer membro do grupo ou o avaliador obtém exatamente os mesmos resultados ao executar o notebook.
- **"Por que tantas bibliotecas?"** Cada uma cumpre uma função específica. O pandas organiza os dados, o seaborn produz gráficos estatísticos, o scipy executa testes de hipótese e o scikit-learn fornece os algoritmos de Machine Learning.

---

## Etapa 2 – Carregamento dos dados via Kaggle

### Objetivo
Obter os dados diretamente da fonte oficial, utilizando o código disponibilizado pelo próprio Kaggle, sem depender de arquivos baixados manualmente.

### Código (arquivo `src/dados.py`)
```python
import kagglehub
from kagglehub import KaggleDatasetAdapter

df_bruto = kagglehub.load_dataset(
    KaggleDatasetAdapter.PANDAS,
    "uciml/breast-cancer-wisconsin-data",   # dataset no Kaggle
    "data.csv",                             # arquivo dentro do dataset
)
```

A função foi colocada em um módulo separado (`src/dados.py`) para ser **reutilizada** na etapa de modelagem, evitando duplicação de código.

### Saída
```
Dimensões: 569 linhas × 33 colunas
```

### Como interpretar
- **569 linhas** = 569 exames.
- **33 colunas** = 30 medidas + `id` + `diagnosis` + uma coluna extra (`Unnamed: 32`), que será investigada na próxima etapa.
- Após o primeiro download, o arquivo fica em **cache local**, e as execuções seguintes não acessam a internet.

### Observação técnica
Na rede corporativa, o download falhou com o erro `CERTIFICATE_VERIFY_FAILED`, pois a rede inspeciona o tráfego HTTPS com um certificado próprio. A solução foi a biblioteca **`truststore`**, que faz o Python utilizar os certificados confiáveis do Windows. Trata-se de uma solução segura, pois **não desativa** a verificação de segurança.

### Perguntas prováveis
- **"Por que não baixar o CSV e colocar no repositório?"** O carregamento via `kagglehub` garante que todos utilizem a mesma versão oficial dos dados e mantém o repositório leve. Ele também segue a abordagem recomendada pelo Kaggle.
- **"De onde vêm esses dados?"** Do repositório da Universidade de Wisconsin (UCI Machine Learning Repository), publicado em 1995. É um dataset clássico e amplamente utilizado em pesquisas.

---

## Etapa 3 – Qualidade dos dados e colunas inúteis

### Objetivo
Verificar se os dados são confiáveis antes de qualquer análise: valores ausentes, duplicados, inválidos e colunas sem utilidade.

### Código
```python
resumo = pd.DataFrame({
    "tipo": df_bruto.dtypes.astype(str),
    "nulos": df_bruto.isna().sum(),
    "% nulos": (df_bruto.isna().mean() * 100).round(1),
    "valores distintos": df_bruto.nunique(),
})

print("Linhas duplicadas:", df_bruto.duplicated().sum())
print("IDs duplicados:   ", df_bruto["id"].duplicated().sum())
print("Valores negativos nas medidas:", int((num < 0).sum().sum()))
print((num == 0).sum()[lambda s: s > 0])   # colunas com zeros
```

### Saída (resumo)
| Coluna | Tipo | Nulos | % nulos | Valores distintos |
|---|---|---|---|---|
| `id` | int64 | 0 | 0% | **569** (um por linha) |
| `diagnosis` | texto | 0 | 0% | 2 (B, M) |
| 30 medidas | float64 | 0 | 0% | entre 411 e 547 |
| `Unnamed: 32` | float64 | **569** | **100%** | 0 |

```
Linhas duplicadas: 0
IDs duplicados:    0
Valores únicos em 'diagnosis': ['B', 'M']
Valores negativos nas medidas: 0
Valores iguais a zero por coluna:
concavity_mean          13
concave points_mean     13
concavity_se            13
concave points_se       13
concavity_worst         13
concave points_worst    13
```

### Como interpretar
1. **Nenhum valor ausente** nas 30 medidas. Não é necessário preencher dados (imputação).
2. **Nenhuma duplicata.** Cada exame aparece uma única vez.
3. **Duas colunas descartadas:**

| Coluna | Motivo |
|---|---|
| `id` | É apenas o número do exame. Não tem significado biológico. Se fosse mantido, o modelo poderia "decorar" os registros em vez de aprender o padrão. |
| `Unnamed: 32` | Está 100% vazia. É um defeito do arquivo CSV: cada linha termina com uma vírgula extra, e o pandas interpreta isso como uma coluna adicional. |

4. **Os zeros são válidos.** Os 13 exames com valor zero nas colunas de concavidade representam núcleos com contorno sem reentrâncias. Não se trata de dado faltante.

### Código da preparação
```python
def preparar_dados(df_bruto):
    df = df_bruto.drop(columns=["id", "Unnamed: 32"])
    y = (df["diagnosis"] == "M").astype(int)   # 1 = maligno, 0 = benigno
    X = df.drop(columns=["diagnosis"])
    return X, y
```
O diagnóstico foi convertido em número (**1 = maligno, 0 = benigno**), pois os algoritmos trabalham com valores numéricos. O resultado são **30 variáveis (X)** e **1 alvo (y)**.

> **Fala sugerida:** "O primeiro passo foi auditar os dados. Não encontramos valores ausentes nem duplicados. Descartamos duas colunas: o ID, que é só um número de cadastro e poderia induzir o modelo a decorar os exames, e uma coluna totalmente vazia, gerada por um defeito de formatação do arquivo. Ficamos com 30 variáveis e o diagnóstico."

### Perguntas prováveis
- **"Por que o ID atrapalharia?"** Por ser único para cada exame, o modelo poderia associar números específicos a diagnósticos, o que se chama *vazamento de informação* ou memorização. Isso não funcionaria com pacientes novos.
- **"E os zeros na concavidade não são dados faltantes?"** Não. Eles aparecem nas mesmas variáveis relacionadas a reentrâncias e são fisicamente possíveis, pois um núcleo pode ter contorno totalmente convexo.

---

## Etapa 4 – Balanceamento das classes

### Objetivo
Verificar se há quantidades semelhantes de casos malignos e benignos. Um desequilíbrio forte pode fazer o modelo favorecer a classe majoritária.

### Código
```python
contagem = rotulo.value_counts()
proporcao = rotulo.value_counts(normalize=True) * 100
sns.countplot(x=rotulo, palette=CORES)
```

### Saída
| Diagnóstico | Quantidade | % |
|---|---|---|
| Benigno | 357 | 62,7% |
| Maligno | 212 | 37,3% |

![Balanceamento das classes](../reports/figuras/01_balanceamento.png)

### Como interpretar
- A razão é de aproximadamente **1,7 benigno para cada maligno**, um **desbalanceamento moderado**.
- Não é grave a ponto de exigir técnicas de geração de dados sintéticos (como SMOTE), mas exige cuidados:
  - **Divisão estratificada:** treino e teste devem manter a mesma proporção de 63% / 37%.
  - **Não usar apenas acurácia.** Um modelo que respondesse sempre "benigno" acertaria 62,7% sem aprender nada.
  - **Priorizar o recall da classe maligna.** No contexto médico, um **falso negativo** (dizer que um câncer é benigno) é muito mais grave que um falso positivo, que apenas leva a um exame complementar.

> **Fala sugerida:** "Temos 63% de casos benignos e 37% de malignos, um desequilíbrio moderado. Isso nos alerta para um ponto importante: um modelo que sempre dissesse 'benigno' acertaria 63% das vezes sem aprender nada. Por isso, na modelagem, vamos priorizar o recall, ou seja, a capacidade de não deixar nenhum câncer passar despercebido."

### Perguntas prováveis
- **"Por que não balancear os dados artificialmente?"** Com 37% na classe minoritária, há exemplos suficientes para o aprendizado. Técnicas como `class_weight="balanced"` ou SMOTE podem ser testadas na modelagem, mas não são obrigatórias.
- **"O que é recall?"** É a proporção dos casos malignos reais que o modelo consegue identificar. Um recall de 95% significa que, de cada 100 cânceres, o modelo detecta 95.

---

## Etapa 5 – Estatísticas descritivas

### Objetivo
Conhecer a escala, a dispersão e o formato das distribuições das variáveis, e comparar os valores médios entre malignos e benignos.

### Código
```python
descr = X.describe().T                       # média, desvio, mínimo, quartis, máximo
descr["assimetria"] = X.skew()               # formato da distribuição
descr["cv"] = descr["std"] / descr["mean"]   # coeficiente de variação

media_por_classe = X.groupby(rotulo).mean().T
media_por_classe["razão M/B"] = media_por_classe["Maligno"] / media_por_classe["Benigno"]
```

### Saída (trecho)
| Variável | Média | Mínimo | Máximo | Assimetria |
|---|---|---|---|---|
| `radius_mean` | 14,13 | 6,98 | 28,11 | 0,94 |
| `area_mean` | 654,89 | 143,50 | 2.501,00 | 1,65 |
| `area_worst` | 880,58 | 185,20 | 4.254,00 | 1,86 |
| `smoothness_mean` | 0,096 | 0,053 | 0,163 | 0,46 |
| `fractal_dimension_se` | 0,004 | 0,001 | 0,030 | 3,92 |

**Média por diagnóstico (maiores diferenças):**

| Variável | Benigno | Maligno | Razão M/B |
|---|---|---|---|
| `concavity_mean` | 0,046 | 0,161 | **3,5×** |
| `area_se` | 21,1 | 72,7 | **3,4×** |
| `concave points_mean` | 0,026 | 0,088 | **3,4×** |
| `area_worst` | 558,9 | 1.422,3 | **2,5×** |
| `radius_mean` | 12,1 | 17,5 | 1,4× |
| ... | | | |
| `fractal_dimension_mean` | 0,063 | 0,063 | **1,0×** (sem diferença) |
| `texture_se` | 1,22 | 1,21 | **1,0×** (sem diferença) |

### Como interpretar
1. **Escalas muito diferentes.** A área chega a milhares, enquanto a dimensão fractal fica na casa dos milésimos. Algoritmos que calculam distâncias (KNN, SVM) ou que dependem da magnitude dos coeficientes (regressão logística) seriam dominados pelas variáveis grandes. Por isso, será necessário **padronizar** os dados (transformar cada variável para média 0 e desvio padrão 1).
2. **Assimetria positiva.** Valores de assimetria acima de 1 indicam uma "cauda longa" à direita: a maioria dos exames tem valores baixos, e alguns poucos têm valores muito altos (geralmente os malignos).
3. **Primeiro indício do padrão.** Nos malignos, a concavidade média é **3,5 vezes maior** e a área do pior núcleo é **2,5 vezes maior**. Já variáveis como dimensão fractal e textura (`_se`) têm praticamente o mesmo valor nas duas classes.

> **Fala sugerida:** "As estatísticas descritivas já dão as primeiras pistas. As variáveis estão em escalas muito diferentes, da casa dos milhares à dos milésimos, o que exige padronização antes da modelagem. E, comparando as médias, os tumores malignos têm núcleos até 2,5 vezes maiores e contornos com 3,5 vezes mais concavidade."

### Perguntas prováveis
- **"O que é padronização?"** É transformar cada variável para que tenha média 0 e desvio padrão 1 (o *z-score*). Assim, todas ficam em escala comparável e nenhuma domina as demais apenas por ter números maiores.
- **"A assimetria é um problema?"** Para modelos de árvore, não. Para modelos lineares, pode ser vantajoso aplicar uma transformação logarítmica, o que será avaliado na modelagem.

---

## Etapa 6 – Distribuições por diagnóstico e testes estatísticos

### Objetivo
Visualizar como cada variável se distribui nos dois grupos e confirmar estatisticamente quais variáveis realmente os diferenciam.

### 6.1 Histogramas das variáveis `_mean`

```python
for ax, col in zip(axes.flat, GRUPOS["mean"]):
    sns.histplot(x=X[col], hue=rotulo, palette=CORES, kde=True,
                 stat="density", common_norm=False, element="step", ax=ax)
```

![Histogramas por diagnóstico](../reports/figuras/02_histogramas_mean.png)

**Como ler:** cada gráfico mostra a distribuição de uma variável, com uma curva para benignos (verde) e outra para malignos (laranja).
- **Curvas separadas** (raio, perímetro, área, concavidade, pontos côncavos) indicam que a variável **diferencia bem** os diagnósticos.
- **Curvas sobrepostas** (dimensão fractal, simetria, suavidade) indicam que a variável, sozinha, **não diferencia** os diagnósticos.

### 6.2 Boxplots padronizados das 30 variáveis

```python
Xz = (X - X.mean()) / X.std()     # padronização (z-score) para comparar na mesma escala
sns.boxplot(data=longo, x="variável", y="valor (z-score)", hue="diagnóstico")
```

![Boxplots padronizados](../reports/figuras/03_boxplots_padronizados.png)

**Como ler um boxplot:** a caixa contém os 50% centrais dos dados, a linha interna é a mediana e os pontos isolados são valores atípicos (*outliers*). Quando as **caixas das duas cores não se sobrepõem**, a variável separa bem os grupos.

**Leitura:**
- Nos grupos `_mean` e `_worst`, as variáveis de **tamanho** e **concavidade** mostram caixas totalmente separadas.
- No grupo `_se`, a maioria das caixas está sobreposta. A exceção são as medidas de tamanho (`radius_se`, `perimeter_se`, `area_se`).
- O grupo `_worst` apresenta a separação mais nítida, o que faz sentido: os núcleos mais anormais são os que mais denunciam o câncer.

### 6.3 Teste de Mann-Whitney U e tamanho de efeito

```python
for col in X.columns:
    m, b = X.loc[y == 1, col], X.loc[y == 0, col]
    u, p = stats.mannwhitneyu(m, b, alternative="two-sided")
    efeito = 2 * u / (len(m) * len(b)) - 1   # correlação rank-biserial
```

**Por que esse teste?** O teste de Mann-Whitney U verifica se os valores de um grupo tendem a ser maiores que os do outro. Foi escolhido no lugar do teste t porque **não exige distribuição normal**, e várias variáveis são assimétricas.

**Duas medidas complementares:**
- **p-valor:** indica se a diferença pode ser atribuída ao acaso. Abaixo de 0,05, a diferença é considerada estatisticamente significativa.
- **Tamanho de efeito (rank-biserial):** indica **o quanto** os grupos diferem, de −1 a +1. Valores próximos de 1 indicam que quase todo maligno tem valor maior que quase todo benigno.

### Saída
| Variável | p-valor | Efeito | Leitura |
|---|---|---|---|
| `perimeter_worst` | 2,6 × 10⁻⁸⁰ | **0,95** | separação quase total |
| `radius_worst` | 1,1 × 10⁻⁷⁸ | **0,94** | separação quase total |
| `area_worst` | 1,8 × 10⁻⁷⁸ | **0,94** | separação quase total |
| `concave points_worst` | 1,9 × 10⁻⁷⁷ | **0,93** | separação quase total |
| `concave points_mean` | 1,0 × 10⁻⁷⁶ | **0,93** | separação quase total |
| ... | | | |
| `symmetry_se` | 0,028 | −0,11 | significativo, mas irrelevante na prática |
| `smoothness_se` | 0,214 | −0,06 | **sem diferença** |
| `fractal_dimension_mean` | 0,537 | −0,03 | **sem diferença** |
| `texture_se` | 0,644 | 0,02 | **sem diferença** |

### Como interpretar
- **27 de 30 variáveis** apresentam diferença estatisticamente significativa entre os grupos.
- **3 variáveis não apresentam diferença:** `fractal_dimension_mean`, `smoothness_se` e `texture_se`.
- O **tamanho de efeito** é mais informativo que o p-valor: com 569 amostras, até diferenças pequenas tornam-se "significativas". As variáveis de **tamanho** (`_worst`) e **pontos côncavos** têm efeito acima de 0,9, o que indica separação quase completa.

> **Fala sugerida:** "Para não depender apenas da observação visual, aplicamos um teste estatístico, o Mann-Whitney, que é adequado para dados assimétricos. Medimos também o tamanho do efeito, que indica o quanto os grupos diferem. As variáveis de tamanho do núcleo e de pontos côncavos tiveram efeito acima de 0,9, ou seja, separação quase total. Já três variáveis, como a dimensão fractal média, não mostraram nenhuma diferença."

### Perguntas prováveis
- **"Por que não usar o teste t?"** O teste t pressupõe distribuição aproximadamente normal. Como muitas variáveis são assimétricas, o Mann-Whitney, que é não paramétrico, é mais apropriado.
- **"Se o p-valor é significativo, a variável é útil?"** Não necessariamente. Com amostras grandes, diferenças minúsculas tornam-se significativas. Por isso o tamanho de efeito foi incluído: `symmetry_se` é significativa (p = 0,028), mas seu efeito (−0,11) é praticamente nulo.
- **"Devemos remover as variáveis sem diferença?"** Isoladamente elas não separam as classes, mas podem contribuir em combinação com outras. A decisão de remoção será validada na modelagem.

---

## Etapa 7 – Correlação e multicolinearidade

### Objetivo
Identificar variáveis que carregam **a mesma informação**. Variáveis redundantes tornam modelos lineares instáveis e dificultam a interpretação de qual variável realmente importa.

### 7.1 Correlação com o diagnóstico

```python
corr_alvo = X.corrwith(y).sort_values()
```

![Correlação com o diagnóstico](../reports/figuras/04_correlacao_com_alvo.png)

| Variável | Correlação com "maligno" |
|---|---|
| `concave points_worst` | 0,79 |
| `perimeter_worst` | 0,78 |
| `concave points_mean` | 0,78 |
| `radius_worst` | 0,78 |
| `perimeter_mean` | 0,74 |

**Leitura:** correlação positiva significa que, **quanto maior o valor, maior a chance de o tumor ser maligno**. As 10 variáveis mais correlacionadas são todas de **tamanho** ou de **concavidade**.

### 7.2 Matriz de correlação entre as variáveis

```python
corr = X.corr()
sns.heatmap(corr, mask=np.triu(np.ones_like(corr, dtype=bool)), cmap="RdBu_r", vmin=-1, vmax=1)
```

![Matriz de correlação](../reports/figuras/05_matriz_correlacao.png)

**Como ler:** cada quadrado mostra a correlação entre duas variáveis. **Vermelho escuro** indica correlação forte positiva, ou seja, as variáveis "andam juntas". Blocos vermelhos indicam **grupos de variáveis redundantes**.

### 7.3 Pares altamente correlacionados

```python
pares_altos = pares[pares["r"].abs() >= 0.90]
```

**Saída:** **21 pares** com correlação ≥ 0,90. Os principais:

| Variável A | Variável B | r |
|---|---|---|
| `radius_mean` | `perimeter_mean` | **0,998** |
| `radius_worst` | `perimeter_worst` | 0,994 |
| `radius_mean` | `area_mean` | 0,987 |
| `radius_mean` | `radius_worst` | 0,970 |
| `concavity_mean` | `concave points_mean` | 0,921 |

### 7.4 Relação entre os grupos `_mean`, `_se` e `_worst`

| Característica | mean × worst | mean × se |
|---|---|---|
| radius | 0,97 | 0,68 |
| perimeter | 0,97 | 0,69 |
| area | 0,96 | 0,80 |
| texture | 0,91 | 0,39 |
| concave points | 0,91 | 0,62 |
| symmetry | 0,70 | 0,45 |

![Redundância geométrica](../reports/figuras/06_redundancia_geometrica.png)

**Leitura:**
- **Raio, perímetro e área são praticamente a mesma informação.** Isso é esperado pela geometria: perímetro ≈ 2πr e área ≈ πr². Conhecendo o raio, os outros dois são previsíveis.
- **`_mean` e `_worst` são muito parecidos** (r entre 0,70 e 0,97). Se a média dos núcleos é alta, o pior núcleo também tende a ser.
- **O grupo `_se` é o mais independente**, mas também o menos útil para o diagnóstico.

### 7.5 VIF (Fator de Inflação da Variância)

```python
def calcular_vif(df):
    Z = StandardScaler().fit_transform(df)
    return pd.Series([variance_inflation_factor(Z, i) for i in range(Z.shape[1])], index=df.columns)
```

**O que é o VIF?** Ele mede o quanto uma variável pode ser prevista a partir das demais. **VIF acima de 10** indica multicolinearidade severa.

**Saída:**
| Variável | VIF |
|---|---|
| `radius_mean` | **3.806** |
| `perimeter_mean` | **3.786** |
| `radius_worst` | 799 |
| `perimeter_worst` | 405 |
| `area_mean` | 348 |

- **23 das 30 variáveis** têm VIF acima de 10.
- Mantendo apenas as 8 variáveis `_mean`, sem perímetro e área, **restam só 2** com VIF acima de 10.

### Como interpretar
As 30 colunas contêm **muito menos que 30 informações independentes**. Para a modelagem, isso significa que:
- **Modelos lineares** (regressão logística) precisarão de seleção de variáveis, regularização ou PCA, pois coeficientes de variáveis redundantes ficam instáveis.
- **Modelos de árvore** (Random Forest) são menos afetados no desempenho, mas a "importância" fica dividida entre as variáveis redundantes.

> **Fala sugerida:** "Descobrimos uma redundância grande. Raio, perímetro e área têm correlação de 0,99, o que faz sentido geometricamente: conhecendo o raio, calculamos os outros dois. Medimos isso com o VIF, que indica o quanto uma variável pode ser prevista pelas demais. Vinte e três das trinta variáveis ultrapassaram o limite de 10. Na prática, as 30 colunas contêm bem menos informações independentes do que parece."

### Perguntas prováveis
- **"Por que a multicolinearidade é um problema?"** Em modelos lineares, quando duas variáveis dizem a mesma coisa, o modelo não consegue decidir qual delas recebe o "crédito". Os coeficientes ficam instáveis e podem até inverter de sinal, o que prejudica a interpretação.
- **"Então devemos remover as variáveis redundantes?"** Há três caminhos: selecionar um representante de cada grupo, aplicar regularização (que faz essa seleção automaticamente) ou usar PCA. As três opções serão comparadas na modelagem.
- **"Correlação implica causalidade?"** Não. A correlação mostra que tamanho e malignidade andam juntos, mas não afirma que um causa o outro. Para a classificação, porém, a associação é suficiente.

---

## Etapa 8 – O padrão que a "máquina" encontra

### Objetivo
Deixar que algoritmos indiquem, de forma objetiva, quais variáveis carregam mais informação sobre o diagnóstico. Três métodos com princípios **diferentes** foram usados para verificar se chegam à mesma conclusão.

### Os três métodos

| Método | Ideia em linguagem simples | Vantagem |
|---|---|---|
| **Informação mútua** | "Quanto saber o valor desta variável reduz a minha dúvida sobre o diagnóstico?" | Não depende de modelo e capta relações não lineares |
| **Random Forest (importância Gini)** | Um conjunto de 300 árvores de decisão aprende a classificar. Mede-se o quanto cada variável foi usada para separar bem as classes. | Captura interações entre variáveis |
| **Regressão logística L1** | Um modelo linear com penalidade que **zera** os pesos das variáveis desnecessárias | Faz seleção automática de variáveis |

### Código
```python
# 1) Informação mútua
mi = mutual_info_classif(X, y, random_state=SEED)

# 2) Random Forest
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
rf = RandomForestClassifier(n_estimators=300, random_state=SEED)
acc_rf = cross_val_score(rf, X, y, cv=cv, scoring="accuracy")
rf.fit(X, y)
imp_rf = rf.feature_importances_

# 3) Regressão logística L1 (com padronização)
logreg = make_pipeline(StandardScaler(), logistica_l1())
acc_lr = cross_val_score(logreg, X, y, cv=cv, scoring="accuracy")
logreg.fit(X, y)
coef = logreg[-1].coef_[0]
```

**Validação cruzada estratificada (5-fold):** os dados são divididos em 5 partes. O modelo treina em 4 partes e é testado na parte restante, repetindo o processo 5 vezes. Isso fornece uma estimativa de desempenho **com dados que o modelo não viu** durante o treino.

### Saída
```
Acurácia exploratória (validação cruzada 5-fold) - Random Forest: 0.953 ± 0.013
Acurácia exploratória (validação cruzada 5-fold) - Logística L1:  0.967 ± 0.020
Variáveis mantidas pela logística L1: 8 de 30
radius_worst           2.235
concave points_worst   1.105
texture_worst          0.736
concave points_mean    0.523
radius_se              0.324
smoothness_worst       0.178
symmetry_worst         0.163
concavity_worst        0.021
```

![Ranking de relevância](../reports/figuras/07_ranking_relevancia.png)

**Ranking consolidado (posição média nos três critérios):**

| Posição | Variável | O que representa |
|---|---|---|
| 1 | `radius_worst` | tamanho do maior núcleo |
| 2 | `concave points_worst` | irregularidade do pior contorno |
| 3 | `concave points_mean` | irregularidade média do contorno |
| 4 | `perimeter_worst` | tamanho do maior núcleo |
| 5 | `area_worst` | tamanho do maior núcleo |

### Como interpretar
1. **Três métodos diferentes, a mesma resposta.** Todos apontam para dois conceitos: o **tamanho do núcleo** e a **irregularidade do contorno**. Isso dá confiança de que o padrão é real e não um artefato de um método específico.
2. **Faz sentido clínico.** Células cancerígenas tendem a ter núcleos maiores e com contornos irregulares, características que os patologistas também observam ao microscópio.
3. **Poucas variáveis bastam.** A regressão logística L1 descartou 22 das 30 variáveis e, ainda assim, acertou cerca de **97%** dos casos na validação cruzada.
4. **A textura aparece como informação complementar.** `texture_worst` não tem correlação tão alta com o diagnóstico, mas é selecionada pela L1 porque traz uma informação **diferente** do tamanho, e não redundante.

> **Importante:** esses modelos são **exploratórios**. A acurácia de 97% não é o resultado final do projeto. A avaliação rigorosa, com conjunto de teste separado, ajuste de hiperparâmetros e foco em recall, será feita na etapa de modelagem.

> **Fala sugerida:** "Em seguida, deixamos a máquina nos dizer o que é importante. Usamos três métodos com lógicas diferentes: informação mútua, Random Forest e regressão logística com regularização L1. Os três chegaram à mesma conclusão: o que define a malignidade é o tamanho do núcleo e a irregularidade do contorno, exatamente o que um patologista observa ao microscópio. A regressão logística usou apenas 8 das 30 variáveis e acertou cerca de 97% dos casos em validação cruzada."

### Perguntas prováveis
- **"Por que usar três métodos?"** Cada método tem vieses próprios. Quando métodos com princípios diferentes concordam, a conclusão é mais robusta.
- **"97% de acurácia não é o resultado final?"** Não. É uma estimativa exploratória para medir o quanto os dados são separáveis. O modelo final será avaliado em um conjunto de teste reservado, com métricas como recall e matriz de confusão.
- **"Por que `texture_worst` aparece na L1 se não é tão correlacionada?"** Porque ela traz uma informação independente do tamanho. A L1 prefere variáveis que **acrescentam** algo novo, em vez de repetir o que outras já informam.
- **"O que é regularização L1?"** É uma penalidade aplicada durante o treino que força os pesos de variáveis pouco úteis a valerem exatamente zero. Na prática, o modelo escolhe sozinho quais variáveis usar.

---

## Etapa 9 – PCA: visualizando os dados em 2 dimensões

### Objetivo
Não é possível visualizar 30 dimensões. A **Análise de Componentes Principais (PCA)** condensa as 30 variáveis em poucos eixos novos, que preservam o máximo possível da informação, e permite ver em um gráfico 2D se os grupos se separam.

### Código
```python
Z = StandardScaler().fit_transform(X)    # padronização (obrigatória para PCA)
pca = PCA(random_state=SEED).fit(Z)
pcs = pca.transform(Z)[:, :2]            # dois primeiros componentes
```

### Saída
```
PC1 explica 44.3% e PC2 19.0% (total 63.2%).
Componentes necessários para 95% da variância: 10 (de 30 variáveis originais).
Acurácia exploratória usando apenas PC1 e PC2: 0.947 ± 0.024
```

![PCA 2D](../reports/figuras/08_pca_2d.png)

**O que cada componente representa (maiores pesos):**

| PC1 (44,3%) | PC2 (19,0%) |
|---|---|
| `concave points_mean` (+0,26) | `fractal_dimension_mean` (+0,37) |
| `concavity_mean` (+0,26) | `fractal_dimension_se` (+0,28) |
| `concave points_worst` (+0,25) | `radius_mean` (−0,23) |
| `compactness_mean` (+0,24) | `area_mean` (−0,23) |
| `perimeter_worst` (+0,24) | |

### Como interpretar
1. **Gráfico da esquerda:** cada ponto é um exame. Os **benignos (verde)** concentram-se à esquerda, e os **malignos (laranja)** espalham-se à direita. A sobreposição existe apenas em uma faixa de fronteira.
2. **PC1 = índice de "tamanho e irregularidade".** Quase todas as variáveis de tamanho e concavidade têm peso positivo e semelhante. Quanto mais à direita, maior e mais irregular é o núcleo, e maior a chance de malignidade.
3. **PC2 = forma fina.** É dominado pela dimensão fractal e contribui pouco para separar as classes.
4. **Gráfico da direita:** **10 componentes** reúnem 95% da informação das 30 variáveis, mais uma confirmação da redundância identificada na etapa 7.
5. **Apenas 2 dimensões já acertam cerca de 95%**, o que mostra que o problema é **altamente separável**.

> **Fala sugerida:** "Para visualizar o padrão, usamos PCA, que comprime as 30 variáveis em poucos eixos. Com só dois eixos, os exames benignos e malignos já formam grupos distintos. O primeiro eixo funciona como um índice de tamanho e irregularidade do núcleo: quanto mais à direita, maior a chance de malignidade. E 10 componentes bastam para reter 95% da informação das 30 variáveis originais."

### Perguntas prováveis
- **"Por que padronizar antes do PCA?"** O PCA busca as direções de maior variância. Sem padronização, a área, que vale milhares, dominaria sozinha o primeiro componente apenas por causa da escala.
- **"Vamos usar PCA no modelo final?"** É uma opção a ser testada. O PCA elimina a multicolinearidade, mas reduz a interpretabilidade, pois os componentes são combinações de variáveis. No contexto médico, explicar a decisão é importante, então a escolha será avaliada com cuidado.
- **"Se dá para ver a separação, para que serve o modelo?"** A separação não é perfeita: há uma zona de fronteira com sobreposição. O valor do modelo está justamente em decidir bem esses casos difíceis, minimizando falsos negativos.

---

## 10. Conclusões e roteiro para o vídeo

### Seis conclusões principais

1. **Dados limpos:** 569 exames, 30 variáveis, sem valores ausentes ou duplicatas. Foram descartados apenas `id` e `Unnamed: 32`.
2. **Desbalanceamento moderado:** 62,7% benignos e 37,3% malignos. Exige divisão estratificada e foco em recall.
3. **O que diferencia o câncer:** o **tamanho do núcleo** (até 2,5× maior) e a **irregularidade do contorno** (até 3,5× maior).
4. **Muita redundância:** 21 pares com r ≥ 0,90 e 23 variáveis com VIF > 10. As 30 colunas contêm poucas informações independentes.
5. **A máquina confirma:** três métodos independentes concordam sobre as variáveis mais relevantes. Com 8 variáveis, a acurácia exploratória foi de cerca de 97%.
6. **Problema altamente separável:** com apenas 2 componentes de PCA, a acurácia foi de cerca de 95%.

### Mensagem central
> O problema é altamente separável com poucas informações. A contribuição do modelo, portanto, não está apenas em obter alta acurácia, mas em **minimizar falsos negativos** e **explicar a decisão** com base em atributos clinicamente interpretáveis.

### Roteiro sugerido para o vídeo (cerca de 3 minutos para a parte de EDA)

| Tempo | Tema | Gráfico a exibir |
|---|---|---|
| 0:00–0:20 | Apresentação do dataset e do objetivo | (tabela das 10 características) |
| 0:20–0:40 | Qualidade dos dados e colunas descartadas | (tabela de nulos) |
| 0:40–1:00 | Balanceamento e a importância do recall | `01_balanceamento.png` |
| 1:00–1:30 | Variáveis que diferenciam os diagnósticos | `03_boxplots_padronizados.png` |
| 1:30–2:00 | Redundância e multicolinearidade | `05_matriz_correlacao.png` |
| 2:00–2:30 | O padrão encontrado pela máquina | `07_ranking_relevancia.png` |
| 2:30–3:00 | PCA e conclusão | `08_pca_2d.png` |

### Próximos passos (modelagem)
Pipeline de pré-processamento, separação entre treino, validação e teste, comparação de dois ou mais modelos, métricas com foco em recall, interpretação com SHAP e discussão crítica dos resultados.

---

## 11. Glossário

| Termo | Definição |
|---|---|
| **Acurácia** | Proporção de previsões corretas sobre o total |
| **Aprendizado supervisionado** | Treinamento com exemplos que já possuem a resposta correta (rótulo) |
| **Boxplot** | Gráfico que resume a distribuição: mediana, quartis e valores atípicos |
| **Correlação (r)** | Medida de −1 a +1 de quanto duas variáveis variam juntas |
| **Falso negativo** | Caso maligno classificado como benigno (o erro mais grave neste problema) |
| **Informação mútua** | Quanto uma variável reduz a incerteza sobre outra |
| **Multicolinearidade** | Situação em que variáveis explicativas são fortemente correlacionadas entre si |
| **Mann-Whitney U** | Teste não paramétrico que compara se um grupo tende a ter valores maiores que outro |
| **p-valor** | Probabilidade de observar a diferença apenas por acaso. Abaixo de 0,05, considera-se significativa. |
| **PCA** | Técnica que condensa muitas variáveis em poucos componentes não correlacionados |
| **Padronização (z-score)** | Transformação para média 0 e desvio padrão 1 |
| **Recall (sensibilidade)** | Proporção dos casos positivos reais que o modelo identifica |
| **Regularização L1** | Penalidade que zera os pesos de variáveis pouco úteis |
| **Tamanho de efeito** | Magnitude prática de uma diferença, independentemente do tamanho da amostra |
| **Validação cruzada** | Avaliação que reveza as partes dos dados usadas para treino e teste |
| **VIF** | Fator de Inflação da Variância. Acima de 10, indica multicolinearidade severa. |
