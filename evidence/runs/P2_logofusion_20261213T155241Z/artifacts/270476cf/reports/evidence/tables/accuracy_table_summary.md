# Accuracy Summary: Best Config per Model

Within each model family, models are sorted by their best mean MAE.

| family     |   rank_in_family | model                         | config                              |   mae_mean |   mae_std |   mse_mean |    r2_mean |   n_folds |
|:-----------|-----------------:|:------------------------------|:------------------------------------|-----------:|----------:|-----------:|-----------:|----------:|
| CNN        |                1 | ResNetVibCNN                  | vib_spec                            |   0.011729 |  0.018008 |   0.000572 |  -2.668810 |       106 |
| CNN        |                2 | ResNetFusion                  | ae_spec+vib_spec+physics            |   0.012933 |  0.025032 |   0.000907 |  -3.649012 |       106 |
| CNN        |                3 | ChannelAttentionCNN           | ae_spec                             |   0.015274 |  0.025502 |   0.001143 |  -7.598609 |       106 |
| CNN        |                4 | ResNetAECNN                   | ae_spec                             |   0.022238 |  0.019608 |   0.002294 |  -3.256357 |       106 |
| CNN        |                5 | MultiscaleSpectrogramCNN      | ae_spec                             |   0.029466 |  0.000000 |   0.004317 |  -0.056453 |         1 |
| Fusion     |                1 | BilinearFusionNetwork         | ae_spec+vib_spec+physics+pp         |   0.013663 |  0.017779 |   0.000665 |  -2.896728 |       106 |
| Fusion     |                2 | GraphNeuralNetworkFusion      | all                                 |   0.014012 |  0.027098 |   0.001115 |  -5.068875 |       106 |
| Fusion     |                3 | PhysicsInformedFusionNet      | all                                 |   0.014886 |  0.030103 |   0.001273 |  -7.930577 |       106 |
| Fusion     |                4 | HierarchicalAttentionNetwork  | ae_features+vib_features+pp         |   0.014898 |  0.026663 |   0.001123 |  -6.114713 |       106 |
| Fusion     |                5 | MultiHeadAttentionFusion      | ae_features+vib_features+pp         |   0.016035 |  0.028318 |   0.001326 |  -8.525539 |       106 |
| Fusion     |                6 | PhysicsGuidedAttentionNetwork | ae_features+vib_features+pp         |   0.023092 |  0.027163 |   0.002220 |  -7.198826 |       106 |
| Fusion     |                7 | CrossAttentionFusion          | ae_features+vib_features+physics+pp |   0.038639 |  0.062830 |   0.005257 | -37.183714 |        16 |
| ML         |                1 | RandomForestModel             | ae_spec+vib_spec                    |   0.009032 |  0.016984 |   0.000523 |  -1.397286 |       106 |
| ML         |                2 | LightGBMModel                 | vib_spec                            |   0.011220 |  0.021566 |   0.000763 |  -2.697351 |       106 |
| ML         |                3 | XGBoostModel                  | vib_spec                            |   0.012680 |  0.027078 |   0.001268 |  -5.677030 |       106 |
| Other      |                1 | TrajectoryCNN                 | vib_trajectory                      |   0.025871 |  0.056464 |   0.003966 | -25.118700 |        16 |
| Other      |                2 | TransferFeatureMLP            | vib_embed                           |   0.033526 |  0.059672 |   0.004685 | -35.352597 |        16 |
| Other      |                3 | SSLResNetVibCNN               | vib_spec                            |   0.046084 |  0.062023 |   0.005811 | -46.122803 |        16 |
| Other      |                4 | TrajectoryAttention           | ae_trajectory                       |   0.046436 |  0.060346 |   0.005634 | -45.352404 |        16 |
| Other      |                5 | MeanTrajectoryMLP             | ae_trajectory+vib_trajectory        |   0.046476 |  0.061829 |   0.005813 | -46.417507 |        16 |
| Tabular DL |                1 | TabTransformerRegressor       | vib_features+pp                     |   0.017258 |  0.025912 |   0.001330 |  -5.559576 |       106 |
| Tabular DL |                2 | FeatureOnlyModel              | ae_features+vib_features+pp         |   0.022984 |  0.032023 |   0.002785 |  -6.875882 |       106 |
| Tabular DL |                3 | AttentionMLP                  | ae_features+vib_features+pp         |   0.038425 |  0.062205 |   0.005210 | -39.428159 |        16 |
| Tabular DL |                4 | PhysicsMLP                    | pp                                  |   0.041217 |  0.025085 |   0.005144 |  -6.423303 |       106 |
| Tabular DL |                5 | ParamsMLP                     | pp                                  |   0.055053 |  0.067242 |   0.007330 | -75.173477 |        16 |
