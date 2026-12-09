Single-image genuine-vs-forged classifier, writer-disjoint (2256 train images, 384 test images). Chance = 0.50.

| Features (one image, no reference) | Test accuracy | Test ROC-AUC |
|---|---|---|
| raw scan statistics (background/ink brightness) | 1.000 | 1.000 |
| after our preprocessing (HOG + ink amount) | 0.612 | 0.657 |
