# Federated learning with client heterogeneity

**Course:** Security & Privacy in AI, MSc AI & Data Science, FH Technikum Wien (Winter 2026)

## Question
How do label skew and size skew across clients affect local and federated (FedAvg) models?

## Design
- UCI Banknote Authentication dataset (1,372 rows; 24 exact duplicates removed before splitting).
- 10 stratified holdouts (seeds), scaling fitted on training data only, leakage checks.
- Five client-partition scenarios: IID, moderate label skew, size skew, both, extreme label skew.
- Same MLP for centralised, local-only and weighted FedAvg training (PyTorch); evaluation at 30, 90 and 150 epochs.

## Results
| Scenario (30 epochs) | Local-model mean accuracy |
|---|---|
| IID | 96.41% |
| Moderate label skew | 94.28% |
| Size skew | 95.79% |
| Label + size skew | 92.28% |
| Extreme label skew | 75.90% |

- Under extreme skew, weighted FedAvg raised accuracy from 75.90% (local mean) to 96.30%.
- Longer local training closed most of the gap (98.27% at 90 epochs, 99.11% at 150); FedAvg reached about 99.5–99.7% at 150 epochs in all scenarios.
- Label heterogeneity cost more than size heterogeneity under a limited budget. The dataset is easy (centralised model: 99.52% at 30 epochs), so a ceiling effect limits differences.

## Stack
Python · PyTorch · NumPy · pandas · SciPy · scikit-learn · Matplotlib
