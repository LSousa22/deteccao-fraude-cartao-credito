# Detecção de Fraudes em Cartões de crédito 

Projeto de Machine Learning que trata o desbalanceamento, treina e compara modelos e explica o que levou uma transação a ser marcada como fraude. O objetivo é desenvolver e comparar modelos capazes de identificar fraudes, priorizando métricas adequadas ao problema e utilizando ferramentas de interpretabilidade para compreender as decisões do modelo.

## 1. O Ponto Central 

O principal desafio é tratar o desbalanceamento no qual 99,8% das transações são normais e só 0,17% são fraude. Um modelo que responde "não é fraude" para tudo acerta quase sempre e não serve para nada, por isso o foco sai da acurácia e vai para a classe de fraude.

Por isso, a avaliação prioriza três métricas:

- **Recall:** Mede quantas fraudes reais o modelo encontrou.

- **Precisão (Precision):** Mede quantas das marcadas como fraude eram mesmo fraude.

- **F1-Score:** Média harmônica entre precisão e recall, permitindo avaliar o equilíbrio entre as duas métricas.

## 2. Base de Dados

Foi utilizado o conjunto de dados Credit Card Fraud Detection, disponibilizado publicamente pelo TensorFlow.

Fonte: https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv

O dataset contém informações sobre transações realizadas com cartões de crédito. As variáveis incluem componentes transformados por PCA, além de informações sobre tempo e valor da transação.

O arquivo é carregado diretamente pela URL, evitando a necessidade de armazená-lo no repositório.

## 3. Preparação dos Dados

As seguintes etapas foram realizadas:

1. Coleta dos dados diretamente da fonte pública.

2. Análise inicial das 5 primeiras linhas e das 31 colunas existentes.

3. Transformação logarítmica da variável "Amount" a fim de reduzir os valores baseados em uma escala muito grande e evitar problemas com o 0 já que log de 0 é inexistente.

4. Separação entre conjuntos de dados e testes por meio das variáveis X e y.

5. Divisão dos dados em treinamento (70%) e teste (30%), utilizando stratify=y para preservar a proporção entre as classes.

6. Ajuste do scaler somente com os dados de treinamento.

O conjunto de teste foi mantido com sua distribuição original, permitindo uma avaliação mais próxima das condições reais do problema.

## 4. Modelagem e Comparação

Foram experimentadas diferentes abordagens para avaliar o impacto dos algoritmos e das estratégias de tratamento do desbalanceamento.

### Modelos utilizados

| Modelo | Estratégia |
|---|---|
| Logistic Regression | Modelo inicial de referência optado pela facilidade |
| Logistic Regression após o Undersampling | Técnica de balanceamento aplicada baseada na classe majoritária |
| Random Forest | Modelo baseado em árvores de decisão |
| Logistic Regression + Pipeline (limiar 0.5) | Organização do pré-processamento e treinamento |
| Logistic Regression (limiar 0.3) | Ajuste do limiar de decisão |
| XGBoost | Algoritmo de Gradient Boosting baseado em árvores de decisão |
| XGBoost otimizado | Busca de hiperparâmetros com GridSearchCV |

### Métricas de avaliação

A comparação considera especificamente a classe 1 (fraude), utilizando:

- Precisão (Precision)
- Recall
- F1-Score

**Resultados obtidos:**

| Modelo | Precision (Fraude) | Recall (Fraude) | F1-Score (Fraude) |
|---|---:|---:|---:|
| Logistic Regression | 0.83 | 0.65 | 0.73 |
| Logistic Regression + Undersampling | 0.05 | 0.88 | 0.10 |
| Random Forest | 0.84 | 0.76 | 0.80 |
| Pipeline Logistic Regression (0.5) | 0.86 | 0.62 | 0.72 |
| Pipeline Logistic Regression (0.3) | 0.80 | 0.66 | 0.72 |
| XGBoost | **0.94** | 0.78 | **0.85** |
| XGBoost + GridSearchCV | 0.80 | **0.80** | 0.80 |

### Análise dos resultados

### Logistic Regression

A Logistic Regression apresentou precisão de 0.83, recall de 0.65 e F1-score de 0.73 para a classe de fraude.

Isso significa que:

- **Precisão (0.83):** 83% das transações identificadas pelo modelo como fraudulentas realmente eram fraudes.
- **Recall (0.65):** O modelo conseguiu identificar 65% das fraudes existentes no conjunto de teste.
- **F1-score (0.73):** Demonstrou um equilíbrio entre precisão e recall.

Apesar do bom desempenho na precisão, o recall de 0.65 indica que aproximadamente 35% das fraudes não foram identificadas pelo modelo.

Esse resultado demonstra a importância de experimentar outras estratégias para melhorar a identificação.

### Logistic Regression + Undersampling

A aplicação do Undersampling provocou uma mudança significativa no comportamento da Logistic Regression.

O recall aumentou de 0.65 para 0.88, demonstrando que o modelo passou a identificar uma proporção maior das transações fraudulentas.

Entretanto, a precisão caiu de 0.83 para 0.05, indicando um aumento expressivo de falsos positivos. Isso significa que muitas transações legítimas passaram a ser classificadas incorretamente como fraudes.

O F1-score também caiu de 0.73 para 0.10, evidenciando o desequilíbrio entre precisão e recall.

Esse experimento demonstra que o balanceamento das classes pode melhorar a identificação da classe minoritária, mas também pode gerar custos elevados devido ao aumento de falsos alarmes.

### Random Forest

O modelo Random Forest apresentou resultados superiores aos dois experimentos anteriores em termos de equilíbrio entre precisão e recall.

Com precisão de 0.84, recall de 0.76 e F1-score de 0.80, demonstrou boa capacidade de identificar transações fraudulentas sem gerar uma quantidade excessiva de falsos positivos.

A utilização de `class_weight="balanced"` permitiu atribuir maior importância à classe minoritária durante o treinamento, sem necessidade de remover transações legítimas do conjunto de dados.

Em comparação com a Logistic Regression inicial, o Random Forest aumentou o recall de 0.65 para 0.76 e o F1-score de 0.73 para 0.80.

### Pipeline Logistic Regression (limiar 0.5) e (limiar 0.3)

Foi utilizada uma Pipeline para organizar as etapas de padronização e treinamento da Logistic Regression.

Inicialmente, o modelo foi avaliado com o limiar padrão de 0.5, alcançando precisão de 0.86, recall de 0.62 e F1-score de 0.72 para a classe de fraude.

Em seguida, o limiar foi reduzido para 0.3, buscando aumentar a identificação de transações fraudulentas.

Com essa alteração, o recall aumentou de 0.62 para 0.66, enquanto a precisão caiu de 0.86 para 0.80. O F1-score permaneceu em 0.72.

O experimento demonstra que a redução do limiar torna o modelo mais sensível à identificação de fraudes, mas também aumenta a ocorrência de falsos positivos.

Apesar da melhora no recall, o ajuste para 0.3 não proporcionou aumento no F1-score.

### XGBoost

O XGBoost apresentou o melhor desempenho entre os modelos avaliados, alcançando precisão de 0.94, recall de 0.78 e F1-score de 0.85 para a classe de fraude.

Foi utilizada a configuração `scale_pos_weight=10`, buscando compensar o desbalanceamento entre as classes durante o treinamento.

O resultado demonstra uma boa capacidade de identificação de transações fraudulentas, mantendo uma alta precisão e reduzindo a quantidade de falsos positivos.

Em comparação com o Random Forest, o XGBoost aumentou a precisão de 0.84 para 0.94, o recall de 0.76 para 0.78 e o F1-score de 0.80 para 0.85.

O XGBoost apresenta o melhor equilíbrio entre identificação de fraudes e confiabilidade das classificações positivas.

### XGBoost com GridSearchCV

Foi utilizado o GridSearchCV para buscar uma configuração mais adequada dos hiperparâmetros do XGBoost, utilizando o recall como métrica de seleção durante a validação cruzada.

A melhor configuração encontrada foi:

- `max_depth=3`
- `n_estimators=50`
- `scale_pos_weight=10`

O modelo otimizado alcançou precisão de 0.80, recall de 0.80 e F1-score de 0.80 para a classe de fraude.

Em comparação com o XGBoost original, houve um aumento no recall de 0.78 para 0.80, acompanhado de uma redução na precisão de 0.94 para 0.80.

O F1-score também apresentou redução de 0.85 para 0.80.

Esse resultado demonstra que a otimização priorizada pelo recall favoreceu a identificação de fraudes, mas não necessariamente produziu o melhor equilíbrio entre precisão e recall.

### Conclusão

Entre os modelos avaliados, o XGBoost apresentou o melhor resultado geral.

Embora o XGBoost otimizado pelo GridSearchCV tenha apresentado recall de 0.80, sua precisão inferior resultou em um F1-score de 0.80.

O Random Forest também apresentou resultados competitivos, com F1-score de 0.80.

Os experimentos demonstraram que diferentes estratégias de tratamento do desbalanceamento e configurações dos modelos produzem resultados distintos. A escolha do melhor modelo depende do equilíbrio desejado entre a identificação de fraudes e a redução de falsos positivos.

## 5. Avaliação do Modelo (Logistic Regression) por outras métricas

Além das métricas de classificação, foram utilizadas ferramentas gráficas para avaliar a capacidade de discriminação da Logistic Regression inicial, utilizada como modelo de referência (baseline): 

### ROC Curve

A ROC Curve analisa a relação entre a taxa de verdadeiros positivos (Recall) e a taxa de falsos positivos em diferentes limiares de decisão.

**Resultado obtido:**

<img width="564" alt="ROC Curve" src="https://github.com/user-attachments/assets/50f76c97-18e0-47eb-ab01-8c6655e08740" />

**Análise do resultado:**

Quanto mais a curva se aproxima do canto superior esquerdo, melhor a capacidade do modelo de identificar fraudes mantendo uma baixa taxa de falsos positivos.

O gráfico demonstra uma boa capacidade de discriminação entre transações fraudulentas e legítimas.

### AUC-ROC

A AUC-ROC representa a área abaixo da curva ROC e resume a capacidade de discriminação do modelo em diferentes limiares.

**Resultado obtido:** 0.9395

**Análise do resultado:**

O valor de aproximadamente 0.94 indica uma boa capacidade de distinguir transações fraudulentas de transações legítimas. Quanto mais próximo de 1, melhor essa capacidade. Um valor próximo de 0.5 representa um modelo aleatório incapaz de distinguir de forma eficaz as transações.

### Precision-Recall Curve

A Precision-Recall Curve permite analisar a relação entre precisão e recall em diferentes limiares de decisão. Essa visualização é especialmente relevante em problemas com classes muito desbalanceadas.

**Resultado obtido:**

<img width="566" alt="Precision-Recall Curve" src="https://github.com/user-attachments/assets/afac7cce-8609-4dc1-99c9-4ef07f662cd0" />

**Análise do resultado:**

O gráfico demonstra o comportamento da precisão conforme o recall aumenta. Em geral, elevar o recall pode provocar uma redução na precisão, pois o modelo passa a identificar mais fraudes, mas também pode gerar mais falsos positivos.

Essa relação permite compreender o equilíbrio entre encontrar fraudes e evitar classificações incorretas de transações legítimas.

## 6. Importância das Variáveis e Interpretabilidade (SHAP)

### Importância das Variáveis

O gráfico apresenta as dez variáveis com maior importância segundo o XGBoost, permitindo identificar quais atributos tiveram maior participação nas decisões do modelo.

<img width="551" alt="Importância das dez principais variáveis" src="https://github.com/user-attachments/assets/2f17054a-bb8f-4e09-a0b0-f44ec693dfab" />

**Análise do resultado:**

A importância das variáveis permite identificar quais atributos foram mais utilizados pelo modelo durante o processo de classificação. Entretanto, essa medida não demonstra, isoladamente, se uma variável aumenta ou diminui a probabilidade de uma transação ser considerada fraude.

### Interpretabilidade (SHAP)

O gráfico em questão (Beeswarm Plot) permite avaliar quanto cada variável puxa a decisão do modelo para "fraude" com valores positivos ou para "normal" com valores negativos.

<img width="865" height="499" alt="SHAP" src="https://github.com/user-attachments/assets/fbbac20b-c2df-4d72-bfc6-2c2103d3d9b1" />

**Análise do resultado:**

Com base no gráfico V14 é a variável mais forte de longe: Os pontos azuis/roxos estão isolados lá na direita, entre +5 e +10 empurram muito forte para fraude (1) e os pontos vermelhos/rosa ficam à esquerda do 0 empurram para normal (0). V4 funciona ao contrário: Pontos vermelhos/rosa vão para a direita aumentam a chance de fraude e os pontos azuis vão para a esquerda puxam para normal. V10, V12, V17, V3, V7 e V16 seguem uma tendência semelhante com o de V14: valores mais baixos tendem a puxar para fraude.

O segundo gráfico (Waterfall Plot) complementa o primeiro permitindo analisar como cada atributo contribuiu para uma classificação específica.

<img width="865" height="573" alt="SHAP 2 0" src="https://github.com/user-attachments/assets/a27e329f-4589-42c7-a399-13da1cae85b4" />

**Análise do resultado:**

A variável V14 apresentou a maior contribuição positiva, com valor SHAP de +7.26, seguida por V4 (+2.34) e V17 (+1.65). Essas variáveis tiveram forte influência no direcionamento da previsão para a classe de fraude. Por outro lado, V13 apresentou contribuição negativa de -0.95, atuando no sentido contrário e aproximando a previsão da classe normal. A saída do modelo partiu de um valor de referência de -6.543 e chegou a 10.177 para essa observação, demonstrando como as contribuições das variáveis modificaram a previsão inicial.

## 7. Diferenças em Relação ao Projeto Original

O projeto desenvolvido teve como objetivo ampliar a abordagem apresentada no projeto original, explorando diferentes estratégias de preparação dos dados, modelagem, avaliação e interpretabilidade.

As principais diferenças foram:

- **Feature Engineering:** Aplicação da transformação logarítmica na variável `Amount`, criando `Amount_log` para reduzir a assimetria da distribuição. A abordagem utilizada priorizou essa variável transformada, em vez de manter as representações `Amount` e `Amount_scaled` presentes no projeto original.

- **Tratamento do desbalanceamento:** Aplicação do Undersampling, utilizando amostras para equilibrar o conjunto de treinamento. A técnica foi escolhida pela simplicidade de implementação e por permitir trabalhar com observações existentes no dataset, sem gerar exemplos estimados como no Oversampling. Também foram exploradas outras estratégias, como `class_weight` e `scale_pos_weight`.

- **Ajuste do limiar de decisão:** Avaliação de diferentes limiares para observar seus efeitos sobre o equilíbrio entre precisão e recall na identificação de fraudes.

- **Visualização da importância das variáveis:** Personalização do gráfico de importância das variáveis, com ajustes de formato, dimensões e cores para facilitar a leitura e interpretação.

- **Interpretabilidade:** Utilização de gráficos SHAP (Beeswarm e Waterfall) para compreender tanto a influência geral das variáveis quanto suas contribuições em previsões individuais.

Dessa forma, o projeto ampliou a implementação original por meio de novas experimentações e análises.

## 8. Tecnologias Utilizadas

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- XGBoost
- SHAP
- Jupyter Notebook

## 9. Como Executar

### 1. Clone o repositório

```bash
git clone https://github.com/LSousa22/deteccao-fraude-cartao-credito
```

### 2. Acesse a pasta do projeto

```bash
cd deteccao-fraude-cartao-credito
```

### 3. Instale as dependências

```bash
pip install pandas numpy matplotlib scikit-learn xgboost shap jupyter
```

### 4. Inicie o Jupyter Notebook

```bash
jupyter notebook
```

### 5. Execute o projeto

Com o Jupyter Notebook aberto no navegador, localize e abra o notebook principal do projeto (`deteccao_fraude.ipynb`) e execute as células em ordem.

**Observação:** a base de dados é carregada diretamente de uma fonte pública do TensorFlow, portanto não é necessário baixar ou armazenar o arquivo CSV manualmente.
