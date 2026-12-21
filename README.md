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

## 5. Avaliação dos Modelos por outras métricas

.                       .                        .              

## 6. Interpretabilidade com SHAP

.                       .                        .

## 7. Diferenças em Relação ao Projeto Original da Expert

.                       .                        .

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

Clone o repositório:

```bash
git clone URL_DO_REPOSITORIO
```

Instale as dependências:

```bash
pip install pandas numpy matplotlib scikit-learn xgboost shap jupyter
```

Inicie o Jupyter Notebook:

```bash
jupyter notebook
```

Abra o notebook do projeto e execute as células em sequência.

**Observação:** É necessária uma conexão com a internet para carregar o conjunto de dados.
