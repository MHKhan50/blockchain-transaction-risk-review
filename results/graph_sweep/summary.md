| Model (features) | Chosen setting | Validation F1 | Test F1 | PR-AUC |
|---|---|---|---|---|
| sage (local) | hidden 256, lr 0.01, 1000 epochs, dropout 0.3 | 0.913 | 0.684 ± 0.007 | 0.697 |
| sage (all) | hidden 64, lr 0.01, 1000 epochs, dropout 0.3 | 0.919 | 0.667 ± 0.040 | 0.701 |
| gcn_skip (local) | hidden 256, lr 0.01, 1000 epochs, dropout 0.3 | 0.746 | 0.537 ± 0.016 | 0.533 |
| gcn_skip (all) | hidden 256, lr 0.01, 1000 epochs, dropout 0.3 | 0.866 | 0.602 ± 0.031 | 0.632 |
