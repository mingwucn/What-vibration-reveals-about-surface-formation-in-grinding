# RandomForest Retraining Report

## Per-config comparison (lower MAE is better)

| Config | LightGBM MAE | RF MAE (1st) | RF better? |
|--------|-------------:|-------------:|:----------:|
| pp | 0.073304 | 0.077929 | ❌ |
| ae_features | 0.043561 | 0.043381 | ✅ |
| vib_features | 0.046240 | 0.047654 | ❌ |
| ae_features+pp | 0.072239 | 0.086473 | ❌ |
| vib_features+pp | 0.066382 | 0.049776 | ✅ |
| ae_features+vib_features | 0.045311 | 0.048883 | ❌ |
| ae_features+vib_features+pp | 0.066156 | 0.050317 | ✅ |
| ae_features+vib_features+physics+pp | 0.066156 | 0.050317 | ✅ |
| ae_spec | 0.038443 | 0.034796 | ✅ |
| vib_spec | 0.027721 | 0.023040 | ✅ |
| ae_spec+vib_spec | 0.028796 | 0.021949 | ✅ |
| ae_spec+vib_spec+pp | 0.028082 | 0.021890 | ✅ |

## Summary

- Average LightGBM MAE: **0.050199** (12 configs)
- Average RF MAE (1st retrain): **0.046367** (12 configs)

**RandomForest is better on average** (0.046367 < 0.050199).
A second retraining with seed=2024 was performed to verify robustness.

## Second RF retraining (seed=2024)

| Config | RF MAE (1st) | RF MAE (2nd) |
|--------|-------------:|-------------:|
| pp | 0.077929 | 0.063760 |
| ae_features | 0.043381 | 0.049715 |
| vib_features | 0.047654 | 0.055210 |
| ae_features+pp | 0.086473 | 0.071147 |
| vib_features+pp | 0.049776 | 0.053654 |
| ae_features+vib_features | 0.048883 | 0.057596 |
| ae_features+vib_features+pp | 0.050317 | 0.053740 |
| ae_features+vib_features+physics+pp | 0.050317 | 0.053740 |
| ae_spec | 0.034796 | 0.040287 |
| vib_spec | 0.023040 | 0.022087 |
| ae_spec+vib_spec | 0.021949 | 0.021008 |
| ae_spec+vib_spec+pp | 0.021890 | 0.020988 |

- Average RF MAE (2nd retrain, seed=2024): **0.046911** (12 configs)
