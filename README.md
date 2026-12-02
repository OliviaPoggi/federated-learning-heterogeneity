# Federated learning: FedAvg vs centralised and local training

**Course:** Security & Privacy in AI, MSc AI & Data Science, FH Technikum Wien (Winter 2026)

Two experiments on how close federated averaging (FedAvg) gets to a model trained on all the data in one place.

| Notebook | Dataset | Implementation | Author |
|---|---|---|---|
| `01_banknote_fedavg_numpy_group11.ipynb` | UCI Banknote Authentication | Neural network and FedAvg from scratch in NumPy | Group 11: Juan Ignacio Ripoll, Olivia Poggi Soqueff, Ayman Ghanem |
| `02_adult_fedavg_flower.ipynb` | UCI Adult (income > 50K) | Logistic regression with the Flower framework | Olivia Poggi Soqueff |

## 1. Banknote: what happens when clients' data is very different? (group project)

**Design**
- 1,372 observations, 4 numerical features; 24 exact duplicates removed (1,348 samples). Stratified 80/20 split, scaler fitted on training data only; 10 repeated splits (seeds).
- Small neural network (4 → 8 tanh → 1 sigmoid), mini-batch SGD, **implemented in NumPy, including FedAvg**.
- 5 clients, **balanced** vs **unbalanced** partitions (class allocations drawn from a Dirichlet distribution, α = 0.3, so some clients hold almost only one class).
- Same data exposure (100 passes) for centralised, federated (50 rounds × 2 local epochs, size-weighted averaging) and local-only training.

**Results** (test accuracy, mean ± std over 10 seeds)

| Partition | Model | Accuracy | F1 |
|---|---|---|---|
| – | Centralised | 0.996 ± 0.003 | 0.996 ± 0.004 |
| Balanced | Federated | 0.994 ± 0.004 | 0.993 ± 0.004 |
| Balanced | Local (mean) | 0.991 ± 0.003 | 0.990 ± 0.004 |
| Unbalanced | Federated | 0.994 ± 0.002 | 0.994 ± 0.002 |
| Unbalanced | Local (mean) | 0.816 ± 0.070 | 0.766 ± 0.103 |
| Unbalanced | Local (worst client) | 0.536 ± 0.095 | 0.321 ± 0.325 |

- With unbalanced data, local models dropped to 81.6% on average while FedAvg stayed at 99.4%.
- 16 of 50 local clients held (almost) only one class; their models averaged 57.1% accuracy. The further a client's class share was from the global share, the worse its model (r = −0.71).
- The federated–local gap grew with stronger class skew and more clients (α from 0.1 to 10; 5 and 10 clients).
- Communicating only once after 100 local epochs lowered FedAvg accuracy (97.6% at α = 0.1), consistent with client drift; two or more rounds stayed close to 99%.

**Limitations:** small, highly separable dataset (ceiling effects); synthetic Dirichlet partitions; full client participation; limited hyperparameter search. Keeping raw data local does not by itself guarantee formal privacy.

## 2. Adult: FedAvg with Flower (individual)

- Predict income > 50K from census data; numeric features standardised, categorical features one-hot encoded.
- Centralised logistic regression vs FedAvg across 5 clients (random equal split, about 4,826 rows each), simulated with **Flower**; 10 rounds.

| Model | Test accuracy |
|---|---|
| Centralised logistic regression | 0.8463 |
| FedAvg, 5 local iterations per round | 0.8449 |
| FedAvg, 1 local iteration per round | 0.8381 |

FedAvg reached the centralised accuracy within about 0.15 points after 10 rounds. With only one local iteration per round it converged more slowly.

## Stack
Python · NumPy · pandas · scikit-learn · Flower (flwr) · Ray · Matplotlib
