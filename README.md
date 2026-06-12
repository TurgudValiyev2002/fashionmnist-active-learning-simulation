# FashionMNIST Active Learning Simulation

![Accuracy by label budget](results/accuracy_by_label_budget.png)

## Motivation

Active learning asks which examples should be labeled first when labels are expensive. A good strategy should reach higher accuracy with fewer labeled samples.

## Dataset and Method

We used real FashionMNIST with an 8,000-image training pool and 2,500-image test set. Logistic classifiers were trained at label budgets from 200 to 4,000 using random sampling, least-confidence sampling, and margin uncertainty sampling.

## Results

| strategy | label_budget | accuracy | macro_f1 |
| --- | --- | --- | --- |
| random | 200 | 0.7524 | 0.7461 |
| random | 500 | 0.7820 | 0.7818 |
| random | 1000 | 0.8060 | 0.8057 |
| random | 2000 | 0.8092 | 0.8096 |
| random | 4000 | 0.8180 | 0.8180 |
| least_confidence | 200 | 0.7396 | 0.7362 |
| least_confidence | 500 | 0.7948 | 0.7930 |
| least_confidence | 1000 | 0.8024 | 0.8014 |
| least_confidence | 2000 | 0.8184 | 0.8173 |
| least_confidence | 4000 | 0.8304 | 0.8298 |
| margin | 200 | 0.7472 | 0.7456 |
| margin | 500 | 0.7984 | 0.7963 |
| margin | 1000 | 0.8144 | 0.8128 |
| margin | 2000 | 0.8200 | 0.8193 |
| margin | 4000 | 0.8284 | 0.8279 |

## Interpretation

Uncertainty sampling helps at larger budgets. At 4,000 labels, least-confidence reaches 0.8304 accuracy and margin reaches 0.8284, both above random sampling at 0.8180. At very small budgets, random sampling is competitive because uncertainty estimates are still weak.

## Limitations

The simulation uses a logistic classifier. A stronger version should repeat the study with learned image features or a small CNN.

## How To Run

```bash
pip install -r requirements.txt
python 1_fashionmnist_active_learning_simulation.py
```
