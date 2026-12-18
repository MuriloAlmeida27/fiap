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
