# Comprehensive sensitivity summary

## Cross-validation schemes (RF ae_logspec + vib_logspec)

| scheme                                |   folds |        mae |
|:--------------------------------------|--------:|-----------:|
| LOGO (16 conditions)                  |      16 | 0.0202235  |
| LOGO by workpiece speed               |       4 | 0.0209701  |
| LOGO by grinding depth                |       4 | 0.0204394  |
| Random 5-fold CV (mean of 5 seeds)    |       5 | 0.00525776 |
| Random 80/20 split (mean of 10 seeds) |      10 | 0.00529534 |

## RF uncertainty calibration strategies

| strategy                            |   coverage |   mean_width |
|:------------------------------------|-----------:|-------------:|
| Condition-aware k-NN                |   0.777961 |    0.0693375 |
| Global OOB scaled                   |   0.803125 |    0.0703953 |
| Naive residual 95%                  |   0.674836 |    0.0264288 |
| Split conformal (1 calib condition) |   0.724342 |    0.0810056 |

Per-condition coverage:

|   test_condition | strategy                            |   coverage |   mean_width |         q |
|-----------------:|:------------------------------------|-----------:|-------------:|----------:|
|                1 | Global OOB scaled                   |   1        |   0.0288041  | 1.60352   |
|                1 | Condition-aware k-NN                |   0.947368 |   0.0225101  | 1.25314   |
|                1 | Split conformal (1 calib condition) |   0.789474 |   0.0168681  | 0.870333  |
|                1 | Naive residual 95%                  |   0.947368 |   0.0260555  | 0.0130278 |
|                2 | Global OOB scaled                   |   1        |   0.033774   | 1.56749   |
|                2 | Condition-aware k-NN                |   1        |   0.0299783  | 1.39133   |
|                2 | Split conformal (1 calib condition) |   1        |   0.0242492  | 1.03457   |
|                2 | Naive residual 95%                  |   1        |   0.0281409  | 0.0140704 |
|                3 | Global OOB scaled                   |   0.65     |   0.0307101  | 1.72887   |
|                3 | Condition-aware k-NN                |   0.7      |   0.031277   | 1.76079   |
|                3 | Split conformal (1 calib condition) |   0.7      |   0.0300075  | 1.79562   |
|                3 | Naive residual 95%                  |   0.6      |   0.0266702  | 0.0133351 |
|                4 | Global OOB scaled                   |   0.95     |   0.0776188  | 1.51783   |
|                4 | Condition-aware k-NN                |   0.95     |   0.0778858  | 1.52306   |
|                4 | Split conformal (1 calib condition) |   1        |   0.143716   | 2.80376   |
|                4 | Naive residual 95%                  |   0.7      |   0.0268779  | 0.0134389 |
|                5 | Global OOB scaled                   |   1        |   0.0276989  | 1.59884   |
|                5 | Condition-aware k-NN                |   1        |   0.0279804  | 1.61508   |
|                5 | Split conformal (1 calib condition) |   1        |   0.0510551  | 2.71198   |
|                5 | Naive residual 95%                  |   1        |   0.0280271  | 0.0140135 |
|                6 | Global OOB scaled                   |   0.8      |   0.0198471  | 1.49379   |
|                6 | Condition-aware k-NN                |   0.8      |   0.0181233  | 1.36405   |
|                6 | Split conformal (1 calib condition) |   0.35     |   0.00779199 | 0.570332  |
|                6 | Naive residual 95%                  |   1        |   0.0285835  | 0.0142917 |
|                7 | Global OOB scaled                   |   0        |   0.197291   | 1.6067    |
|                7 | Condition-aware k-NN                |   0        |   0.192665   | 1.56903   |
|                7 | Split conformal (1 calib condition) |   0.15     |   0.257972   | 2.14296   |
|                7 | Naive residual 95%                  |   0        |   0.0226369  | 0.0113185 |
|                8 | Global OOB scaled                   |   1        |   0.290913   | 1.48066   |
|                8 | Condition-aware k-NN                |   1        |   0.295836   | 1.50571   |
|                8 | Split conformal (1 calib condition) |   1        |   0.433767   | 2.1749    |
|                8 | Naive residual 95%                  |   0        |   0.0271783  | 0.0135892 |
|                9 | Global OOB scaled                   |   1        |   0.0877698  | 1.5664    |
|                9 | Condition-aware k-NN                |   1        |   0.0924567  | 1.65005   |
|                9 | Split conformal (1 calib condition) |   1        |   0.0907711  | 1.749     |
|                9 | Naive residual 95%                  |   0.65     |   0.0278431  | 0.0139215 |
|               10 | Global OOB scaled                   |   0.85     |   0.0592302  | 1.51075   |
|               10 | Condition-aware k-NN                |   0.7      |   0.0396329  | 1.0109    |
|               10 | Split conformal (1 calib condition) |   0.95     |   0.0555338  | 2.44127   |
|               10 | Naive residual 95%                  |   0.8      |   0.0269823  | 0.0134911 |
|               11 | Global OOB scaled                   |   0.9      |   0.0393882  | 1.49825   |
|               11 | Condition-aware k-NN                |   0.9      |   0.0388081  | 1.47618   |
|               11 | Split conformal (1 calib condition) |   0.65     |   0.0230496  | 0.983865  |
|               11 | Naive residual 95%                  |   0.8      |   0.0254917  | 0.0127459 |
|               12 | Global OOB scaled                   |   0.75     |   0.0247248  | 1.67263   |
|               12 | Condition-aware k-NN                |   0.7      |   0.0236616  | 1.60071   |
|               12 | Split conformal (1 calib condition) |   0.25     |   0.0107792  | 0.815474  |
|               12 | Naive residual 95%                  |   0.75     |   0.0257704  | 0.0128852 |
|               13 | Global OOB scaled                   |   0.4      |   0.0239891  | 1.55903   |
|               13 | Condition-aware k-NN                |   0.35     |   0.0186226  | 1.21026   |
|               13 | Split conformal (1 calib condition) |   0.45     |   0.0250717  | 1.53685   |
|               13 | Naive residual 95%                  |   0.4      |   0.0248427  | 0.0124214 |
|               14 | Global OOB scaled                   |   0.9      |   0.128366   | 1.53847   |
|               14 | Condition-aware k-NN                |   0.95     |   0.150843   | 1.80787   |
|               14 | Split conformal (1 calib condition) |   0.95     |   0.0802827  | 0.744772  |
|               14 | Naive residual 95%                  |   0.45     |   0.0254536  | 0.0127268 |
|               15 | Global OOB scaled                   |   0.65     |   0.0277649  | 1.56397   |
|               15 | Condition-aware k-NN                |   0.5      |   0.0262363  | 1.47787   |
|               15 | Split conformal (1 calib condition) |   0.35     |   0.0136156  | 0.686941  |
|               15 | Naive residual 95%                  |   0.75     |   0.026462   | 0.013231  |
|               16 | Global OOB scaled                   |   1        |   0.0284351  | 1.59894   |
|               16 | Condition-aware k-NN                |   0.95     |   0.022882   | 1.28668   |
|               16 | Split conformal (1 calib condition) |   1        |   0.0315602  | 1.70776   |
|               16 | Naive residual 95%                  |   0.95     |   0.0258442  | 0.0129221 |

## Modality ablation (RF)

| config   |       mae |
|:---------|----------:|
| AE only  | 0.0295651 |
| Vib only | 0.0207184 |
| AE + Vib | 0.0202235 |

## Frequency-band ablation (RF)

| config               |       mae |
|:---------------------|----------:|
| Full AE + Vib        | 0.0202235 |
| AE >1 MHz removed    | 0.0202632 |
| Vib 2-15 kHz removed | 0.0202265 |
| Both removed         | 0.0208068 |
