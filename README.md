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

2. Análise inicial das 5 primeiras linhas e 20 colunas das 31 colunas existentes.

3. Transformação logarítmica da variável "Amount" a fim de reduzir os valores baseados em uma escala muito grande e evitar problemas com o 0 já que log de 0 é inexistente.

4. Separação entre conjuntos de dados e testes por meio das variáveis X e y.

5. Divisão dos dados em treinamento (70%) e teste (30%), utilizando stratify=y para preservar a proporção entre as classes.

6. Ajuste do scaler somente com os dados de treinamento.

O conjunto de teste foi mantido com sua distribuição original, permitindo uma avaliação mais próxima das condições reais do problema.

## 4. Modelagem e Comparação

.........
