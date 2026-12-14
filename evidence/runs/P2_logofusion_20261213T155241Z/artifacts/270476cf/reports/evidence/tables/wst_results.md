# WST representation results (LOGO 16-fold)

| model                | config            | MAE (µm)        | MSE             | R²              |   folds |
|:---------------------|:------------------|:----------------|:----------------|:----------------|--------:|
| RandomForestModel    | ae_wst            | 0.0368 ± 0.0674 | 0.0063 ± 0.0181 | -52.75 ± 112.05 |      16 |
| RidgeRegressionModel | ae_wst            | 0.0399 ± 0.0470 | 0.0042 ± 0.0104 | -51.06 ± 69.79  |      16 |
| LightGBMModel        | ae_wst            | 0.0412 ± 0.0686 | 0.0069 ± 0.0185 | -66.67 ± 127.26 |      16 |
| ShallowMLPModel      | ae_wst            | 0.0539 ± 0.0660 | 0.0078 ± 0.0173 | -99.06 ± 164.83 |      16 |
| LightGBMModel        | ae_wst+vib_wst    | 0.0302 ± 0.0635 | 0.0050 ± 0.0171 | -31.84 ± 98.34  |      16 |
| RidgeRegressionModel | ae_wst+vib_wst    | 0.0329 ± 0.0389 | 0.0029 ± 0.0075 | -41.65 ± 83.35  |      16 |
| RandomForestModel    | ae_wst+vib_wst    | 0.0334 ± 0.0542 | 0.0044 ± 0.0120 | -61.26 ± 142.80 |      16 |
| LightGBMModel        | ae_wst+vib_wst+pp | 0.0304 ± 0.0632 | 0.0050 ± 0.0172 | -32.35 ± 98.73  |      16 |
| RandomForestModel    | ae_wst+vib_wst+pp | 0.0338 ± 0.0557 | 0.0046 ± 0.0128 | -57.69 ± 126.28 |      16 |
| RidgeRegressionModel | ae_wst+vib_wst+pp | 0.0343 ± 0.0396 | 0.0031 ± 0.0077 | -41.00 ± 75.58  |      16 |
| LightGBMModel        | vib_wst           | 0.0225 ± 0.0358 | 0.0019 ± 0.0050 | -13.99 ± 31.47  |      16 |
| RandomForestModel    | vib_wst           | 0.0248 ± 0.0336 | 0.0020 ± 0.0048 | -25.39 ± 47.95  |      16 |
| RidgeRegressionModel | vib_wst           | 0.0310 ± 0.0356 | 0.0025 ± 0.0066 | -25.28 ± 38.63  |      16 |
| ShallowMLPModel      | vib_wst           | 0.0375 ± 0.0436 | 0.0038 ± 0.0092 | -48.83 ± 75.93  |      16 |
