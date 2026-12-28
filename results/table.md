| Model | Input | Seeds | macro-F1 | macro-F1 (0.5 cut-off) | micro-F1 | macro ROC-AUC | ECE |
|---|---|---|---|---|---|---|---|
| bow | narrative | 3 | 0.503 ± 0.002 | 0.376 ± 0.003 | 0.610 ± 0.002 | 0.910 ± 0.001 | 0.017 ± 0.000 |
| distilroberta-base | narrative | 3 | 0.546 ± 0.003 | 0.408 ± 0.003 | 0.621 ± 0.018 | 0.912 ± 0.001 | 0.019 ± 0.000 |
| microsoft/deberta-v3-base | narrative | 3 | 0.553 ± 0.002 | 0.443 ± 0.013 | 0.649 ± 0.003 | 0.918 ± 0.003 | 0.016 ± 0.001 |
| microsoft/deberta-v3-base (1024 tokens) | narrative | 1 | 0.554 | 0.444 | 0.640 | 0.921 | 0.016 |
| tfidf | narrative | 1 | 0.569 | 0.437 | 0.642 | 0.922 | 0.018 |
| distilroberta-base (10 epochs) | narrative | 3 | 0.578 ± 0.002 | 0.517 ± 0.005 | 0.650 ± 0.003 | 0.922 ± 0.001 | 0.015 ± 0.000 |
| microsoft/deberta-v3-base (10 epochs) | narrative | 3 | 0.583 ± 0.002 | 0.537 ± 0.008 | 0.658 ± 0.004 | 0.923 ± 0.002 | 0.013 ± 0.000 |
| microsoft/deberta-v3-base | synopsis+narrative | 1 | 0.593 | 0.481 | 0.666 | 0.925 | 0.015 |
