# Relatório – Testes dos modelos de classificação

## 1. Objetivo

Comparar cinco algoritmos de classificação para o diagnóstico de tumores de mama (maligno × benigno),
com os hiperparâmetros padrão do scikit-learn, usando os dados prontos de `dados/processados/`.

## 2. Dados

| Conjunto | Exames | Malignos | Uso |
|---|---|---|---|
| `treino.csv` | 341 | 127 | treino dos modelos |
| `validacao.csv` | 114 | 43 | avaliação e comparação |
| `teste.csv` | 114 | 42 | não utilizado; reservado à avaliação final do modelo escolhido |

As 21 variáveis já estão padronizadas com a média e o desvio-padrão do treino (notebook 02).

## 3. Métricas

A classe positiva é **maligno**.

| Métrica | Definição |
|---|---|
| Accuracy | (VP + VN) / total |
| Recall (sensibilidade) | VP / (VP + FN): proporção de malignos detectados |
| Precisão | VP / (VP + FP): proporção de alertas de malignidade corretos |
| F1 | média harmônica entre precisão e recall |
| Especificidade | VN / (VN + FP): proporção de benignos reconhecidos |
| ROC-AUC | capacidade de ordenar malignos acima de benignos, independentemente do limiar |

**Métrica principal: recall.** Um falso negativo (câncer classificado como benigno) atrasa o tratamento e é o
erro de maior custo. O F1 e a precisão impedem que o recall seja obtido à custa de excesso de falsos positivos.
A accuracy é reportada, mas não decide: com 37% de malignos, o baseline atinge 62% sem detectar nenhum caso.

## 4. Métodos

| Script | Modelo | Funcionamento | Ponto forte | Limitação |
|---|---|---|---|---|
| `00` | Baseline | sempre prevê a classe mais frequente do treino (benigno) | define o piso de desempenho | não usa as variáveis |
| `01` | Regressão Logística | soma ponderada das variáveis convertida em probabilidade (sigmoide) | interpretável; referência em estudos clínicos | fronteira linear |
| `02` | KNN (k = 5) | diagnóstico da maioria entre os 5 exames de treino mais próximos | não supõe forma para a fronteira | sensível à escala e a variáveis pouco informativas |
| `03` | Árvore de Decisão | sequência de regras do tipo "variável > limiar" | fácil de visualizar e explicar | propensa a *overfitting* sem limite de profundidade |
| `04` | Random Forest | votação de 100 árvores treinadas com amostras diferentes | estável; fornece importância das variáveis | menos transparente que uma árvore única |
| `05` | SVM (RBF) | fronteira de máxima margem entre as classes, com kernel não linear | eficaz em bases pequenas e padronizadas | baixa interpretabilidade direta |

## 5. Procedimento

1. Treino de cada modelo com `treino.csv` e avaliação em `validacao.csv`.
2. Geração da matriz de confusão da validação.
3. Validação cruzada estratificada 5-fold no treino. Nesta etapa os dados são lidos do Kaggle e o
   pré-processamento (`criar_preprocessador()`) é colocado dentro de um `Pipeline` com o modelo, para que a
   padronização seja reaprendida a cada rodada. Usar `treino.csv` diretamente causaria vazamento, pois ele foi
   padronizado com todas as linhas do treino. A divisão reproduz exatamente a do notebook 02 (`random_state=42`).

## 6. Resultados

### 6.1 Validação (114 exames, 43 malignos)

| Modelo | Accuracy | Recall | Precisão | F1 | ROC-AUC | FN | FP |
|---|---|---|---|---|---|---|---|
| Regressão Logística | 0,982 | **0,977** | 0,977 | **0,977** | 0,997 | **1** | 1 |
| Árvore de Decisão | 0,921 | 0,977 | 0,840 | 0,903 | 0,932 | 1 | 8 |
| SVM | 0,974 | 0,953 | 0,976 | 0,965 | 0,998 | 2 | 1 |
| Random Forest | 0,965 | 0,953 | 0,953 | 0,953 | 0,993 | 2 | 2 |
| KNN | 0,956 | 0,907 | 0,975 | 0,940 | 0,991 | 4 | 1 |
| Baseline | 0,623 | 0,000 | 0,000 | 0,000 | 0,500 | 43 | 0 |

### 6.2 Validação cruzada 5-fold no treino

| Modelo | Recall (média) | Recall (desvio) | F1 (média) |
|---|---|---|---|
| Regressão Logística | **0,930** | **0,046** | **0,951** |
| SVM | 0,906 | 0,087 | 0,930 |
| Árvore de Decisão | 0,899 | 0,093 | 0,904 |
| Random Forest | 0,899 | 0,104 | 0,914 |
| KNN | 0,875 | 0,104 | 0,915 |

## 7. Análise

- Todos os modelos superam o baseline com ampla margem.
- A **Regressão Logística** teve o melhor desempenho na validação (1 falso negativo e 1 falso positivo) e na
  validação cruzada, com o maior recall médio e a menor variação entre rodadas. A fronteira entre as classes é
  aproximadamente linear nas variáveis padronizadas.
- O **SVM** teve ROC-AUC equivalente e 2 falsos negativos na validação.
- A **Árvore de Decisão** igualou o recall da Regressão Logística na validação, mas com 8 falsos positivos,
  a menor ROC-AUC e alta variação na validação cruzada, comportamento típico de *overfitting*.
- O **KNN** teve o maior número de falsos negativos (4).
- Com 43 malignos na validação, cada erro altera o recall em cerca de 2,3 pontos percentuais. Por isso, a
  validação cruzada é usada como confirmação do ranking.

**Conclusão:** Regressão Logística e SVM seguem para o ajuste de hiperparâmetros e do limiar de decisão.

## 8. Ajuste fino (`07_ajuste_fino.py`)

### 8.1 Busca de hiperparâmetros

`GridSearchCV` com validação cruzada estratificada 5-fold no treino; critério de escolha: maior F1 médio.
O recall é priorizado na etapa seguinte, pelo limiar de decisão.

| Modelo | Hiperparâmetros testados | Combinações |
|---|---|---|
| Regressão Logística | `C` ∈ {0,01; 0,1; 1; 10; 100}, `class_weight` ∈ {None, balanced}, limiar de correlação ∈ {0,90; None} | 20 |
| SVM | `C` ∈ {0,1; 1; 10; 100}, `gamma` ∈ {scale; 0,001; 0,01; 0,1}, `class_weight` ∈ {None, balanced}, limiar de correlação ∈ {0,90; None} | 64 |

| Modelo | Versão | Recall CV | F1 CV | Recall val. | FN val. | FP val. |
|---|---|---|---|---|---|---|
| Regressão Logística | padrão | 0,930 | 0,951 | 0,977 | 1 | 1 |
| Regressão Logística | ajustada (`C=0,1`, balanced, 30 var.) | **0,961** | 0,965 | 0,953 | 2 | 2 |
| SVM | padrão | 0,906 | 0,930 | 0,953 | 2 | 1 |
| SVM | ajustado (`C=10`, `gamma=0,001`, balanced, 30 var.) | **0,961** | 0,969 | 0,953 | 2 | 2 |

O ajuste elevou o recall médio da validação cruzada (341 exames) e reduziu sua variação. Na validação (114 exames),
a diferença entre a versão padrão e a ajustada da Regressão Logística é de um exame em cada tipo de erro, dentro da
variação esperada para esse tamanho de amostra. A escolha segue a validação cruzada, por se basear em mais exames.

### 8.2 Limiar de decisão

Previsões *out-of-fold* (`cross_val_predict`) da Regressão Logística ajustada no treino; regra: maior limiar com
recall ≥ 98%. Limiar obtido: **0,378**.

| Conjunto | Limiar | Recall | Precisão | Especificidade | FN | FP |
|---|---|---|---|---|---|---|
| Treino (out-of-fold) | 0,50 | 0,961 | 0,968 | 0,981 | 5 | 4 |
| Treino (out-of-fold) | 0,38 | 0,984 | 0,940 | 0,963 | 2 | 8 |
| Validação | 0,50 | 0,953 | 0,953 | 0,972 | 2 | 2 |
| Validação | 0,38 | **0,977** | 0,894 | 0,930 | **1** | 5 |

A meta de 98% é uma decisão de projeto para triagem; o valor deve ser validado com a equipe médica.

### 8.3 Modelo final

**Regressão Logística**, `C = 0,1`, `class_weight = "balanced"`, 30 variáveis padronizadas, limiar de decisão 0,378.
Escolhida em vez do SVM pelo desempenho equivalente na validação cruzada, aliado à interpretabilidade dos
coeficientes e às probabilidades diretas, que permitem o ajuste do limiar.

## 9. Avaliação final e interpretação (`08_teste_final.py`)

### 9.1 Teste (114 exames, 42 malignos)

Avaliação única, após todas as decisões. Modelo treinado apenas com o treino.

| Conjunto | Limiar | Accuracy | Recall | Precisão | F1 | Especificidade | ROC-AUC | FN | FP |
|---|---|---|---|---|---|---|---|---|---|
| Teste | 0,38 (oficial) | 0,947 | **0,976** | 0,891 | 0,932 | 0,931 | 0,997 | **1** | 5 |
| Teste | 0,50 (referência) | 0,982 | 0,952 | 1,000 | 0,976 | 1,000 | 0,997 | 2 | 0 |
| Validação | 0,38 | 0,947 | 0,977 | 0,894 | 0,933 | 0,930 | 0,995 | 1 | 5 |

Teste e validação têm resultados praticamente idênticos, o que indica ausência de sobreajuste às decisões tomadas
na validação.

### 9.2 Erros

- 5 falsos positivos, todos com probabilidade entre 0,40 e 0,50 (faixa incluída pela redução do limiar).
- 1 falso negativo, com probabilidade 0,23. Seria necessário um limiar ≤ 0,23 para detectá-lo, o que geraria
  muitos falsos positivos.

### 9.3 Interpretação

| Técnica | O que mede |
|---|---|
| Coeficientes | efeito de +1 desvio-padrão da variável no log-odds de malignidade |
| Importância por permutação | piora da log-loss no teste ao embaralhar a variável (30 repetições) |
| SHAP (`LinearExplainer`) | contribuição de cada variável em cada previsão, global e por exame |

As três técnicas apontam os mesmos grupos de variáveis:

- **textura** (`texture_worst`, `texture_mean`);
- **pontos côncavos** (`concave points_mean`, `concave points_worst`);
- **tamanho do núcleo** (`radius`, `perimeter`, `area`, sobretudo `_worst`).

Todos têm coeficiente positivo: valores maiores aumentam a probabilidade de malignidade, o que é coerente com a
EDA e com os critérios citopatológicos (núcleos maiores, contorno irregular e cromatina heterogênea). Como as 30
variáveis foram mantidas, a regularização distribui o peso entre variáveis correlacionadas (por exemplo, raio,
perímetro e área). O efeito deve ser lido por grupo.

O falso negativo tem textura cerca de 0,8 desvio-padrão abaixo da média, padrão típico de tumores benignos, e
esse fator superou a contribuição dos pontos côncavos (SHAP, gráfico de cascata).
