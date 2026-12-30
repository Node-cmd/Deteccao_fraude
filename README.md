# Detecção de fraude em cartão de crédito

Notebook: [`deteccao_fraude.ipynb`](deteccao_fraude.ipynb)

## O problema

Identificar transações fraudulentas em uma base real em que só 0.17% das transações são fraude. Um modelo que responde sempre "não é fraude" acerta quase tudo e não detecta nada. Por isso a avaliação usa recall, precisão e F1 da classe de fraude, e não a acurácia.

Base: https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv (lida direto pelo link, não está no repositório).

## Preparação dos dados

- Verificação de valores ausentes (nenhum), duplicatas, proporção das classes e distribuições.
- `log1p` no valor da transação (`Amount`).
- Separação 70/30 com `stratify`.
- `StandardScaler` dentro de um `Pipeline`, ajustado apenas com o treino.

## Comparação dos modelos (classe fraude, conjunto de teste)

| Modelo | Limiar | Recall | Precisão | F1 | Fraudes detectadas | Fraudes perdidas | Falsos alarmes |
|---|---|---|---|---|---|---|---|
| Regressão Logística | 0.500 | 0.872 | 0.065 | 0.121 | 129 | 19 | 1863 |
| Random Forest | 0.500 | 0.709 | 0.972 | 0.820 | 105 | 43 | 3 |
| XGBoost | 0.500 | 0.777 | 0.891 | 0.830 | 115 | 33 | 14 |
| RF + undersampling | 0.500 | 0.878 | 0.068 | 0.125 | 130 | 18 | 1795 |
| RF + oversampling | 0.500 | 0.723 | 0.973 | 0.829 | 107 | 41 | 3 |
| RF ajustado | 0.500 | 0.791 | 0.713 | 0.750 | 117 | 31 | 47 |
| RF ajustado (final) | 0.300 | 0.838 | 0.440 | 0.577 | 124 | 24 | 158 |

## Limiar de decisão e SHAP

O modelo final é um Random Forest ({'max_depth': 8, 'min_samples_leaf': 5}) com limiar **0.3**, abaixo do padrão 0,5, para priorizar a detecção de fraudes. Resultado no teste: recall 0.838, precisão 0.440 e F1 0.577.

Variáveis que mais pesaram segundo o SHAP:

- **V14** (impacto médio 0.095): valores baixos tendem a aumentar o risco de fraude
- **V12** (impacto médio 0.062): valores baixos tendem a aumentar o risco de fraude
- **V4** (impacto médio 0.060): valores altos tendem a aumentar o risco de fraude
- **V10** (impacto médio 0.057): valores baixos tendem a aumentar o risco de fraude
- **V3** (impacto médio 0.045): valores baixos tendem a aumentar o risco de fraude

## O que mudei em relação ao roteiro da Expert

- A padronização aprende só com o treino, dentro do `Pipeline`, para todos os modelos.
- Levei o Random Forest para o `Pipeline` com ajuste de limiar.
- Comparei `class_weight` com undersampling e oversampling.
- No `GridSearchCV`, escolhi pelo recall exigindo precisão mínima de 0.50.
- Analisei o limiar com validação cruzada no treino.

## Como executar

Abra o notebook no Google Colab e use *Ambiente de execução → Executar tudo*.
