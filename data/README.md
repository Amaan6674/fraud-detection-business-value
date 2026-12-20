# Data

The dataset is **not included** in this repository. Download it from its original source.

| | |
|---|---|
| Dataset | *Credit Card Fraud Detection*, Version 3 |
| Publisher | Machine Learning Group – ULB (Université Libre de Bruxelles) |
| Source | <https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud> |
| Licence | Open Database License (ODbL) — check the dataset page for the current terms |
| Described in | A. Dal Pozzolo, O. Caelen, R. A. Johnson and G. Bontempi, "Calibrating Probability with Undersampling for Unbalanced Classification," *Proc. IEEE SSCI*, 2015, pp. 159–166, doi:10.1109/SSCI.2015.33 |

## Download and check

1. Download the dataset from Kaggle (a free account is required) and unzip it.
2. Place `creditcard.csv` in this folder: `data/creditcard.csv`.
3. Verify that you have the same version as the study:

```
shasum -a 256 data/creditcard.csv      # Linux: sha256sum data/creditcard.csv
# 76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89  (150,828,752 bytes)
```

The file holds 284,807 card transactions by European cardholders over two days in September
2013, of which 492 are fraudulent. Apart from `Time`, `Amount` and `Class`, the features are
anonymised principal components supplied by the data owner.

## Files derived from the dataset

`results/predictions.npz` contains, for every fold, the model scores together with the fraud
labels (`y`) and transaction amounts (`amount`) taken from the dataset, and the results files in
`results/` are computed from them. These derived files are distributed so that every reported
number can be reproduced exactly. They are a derivative of the ULB dataset and are made
available under the same licence (ODbL), with attribution to the Machine Learning Group – ULB
and the publication above. The MIT licence in `LICENSE` applies only to the original code.
