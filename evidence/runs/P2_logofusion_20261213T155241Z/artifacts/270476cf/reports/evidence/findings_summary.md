# Concise Findings Summary

*Generated: 2026-06-29 16:56*

*Based on single-repeat LOGO cv_results JSONs (comparable across model families).*

## Best results so far

| Rank | Note | Model | Config | MAE (µm) | Std (µm) | R² |
|------|------|-------|--------|----------|----------|-----|
| 1 | Overall best | RandomForestModel | `ae_logspec+vib_logspec` | 0.02001 | 0.03450 | -10.815 |
| 2 | Best transparent ML | RandomForestModel | `ae_logspec+vib_logspec` | 0.02001 | 0.03450 | -10.815 |
| 3 | Best deep learning | ResNetVibCNN | `vib_spec` | 0.02682 | 0.04431 | -23.034 |

## Head-to-head comparison

- **Best DL** (`ResNetVibCNN / vib_spec`): MAE = 0.02682 µm ± 0.04431 µm.
- **Best ML** (`RandomForestModel / ae_logspec+vib_logspec`): MAE = 0.02001 µm ± 0.03450 µm.
- **Gap:** DL is +0.00681 µm (+34.0%) relative to best ML.

## Statistical significance

| Comparison | MAE A | MAE B | Median Δ | p raw | p Holm | Significant (α=0.05) |
|------------|-------|-------|----------|-------|--------|----------------------|
| Best RF (transparent ML) vs Best DL | 0.02001 | 0.02682 | -0.00424 | 0.09344 | 0.7476 | No |
| Best RF (spectrogram) vs Best WST | 0.02001 | 0.02255 | -0.00089 | 0.3755 | 1 | No |
| RF spectrogram vs Ridge spectrogram | 0.02101 | 0.02483 | -0.00570 | 0.03354 | 0.3354 | No |
| RF WST vs Ridge WST | 0.02479 | 0.03102 | -0.00751 | 0.09344 | 0.7476 | No |
| RF spectrogram vs Shallow MLP features | 0.02101 | 0.04954 | -0.01965 | 3.052e-05 | 0.0003357 | Yes |
| RF vib_spec vs ResNetVibCNN vib_spec | 0.02209 | 0.02682 | -0.00289 | 0.05768 | 0.5191 | No |
| RF AE+VIB logspec vs RF VIB logspec | 0.02001 | 0.02228 | 0.00007 | 0.8603 | 1 | No |
| RF logspec vs RF spec | 0.02001 | 0.02101 | -0.00058 | 0.5619 | 1 | No |
| Best RF vs Best LightGBM | 0.02001 | 0.02500 | -0.00050 | 0.3755 | 1 | No |
| ResNetVibCNN vs BilinearFusion | 0.02682 | 0.03167 | -0.00296 | 0.2979 | 1 | No |
| LightGBM WST vib vs ResNetVibCNN vib_spec | 0.02255 | 0.02682 | -0.00201 | 0.1591 | 0.9543 | No |

## Interpretability & uncertainty

- SHAP summary plots: 30 generated.
- Grad-CAM overlays: 0 generated.
- MC-dropout calibration plots: 2 generated.

## Signal-representation comparison

| Rank | Model | Config | MAE (µm) | Std (µm) | Representation |
|------|-------|--------|----------|----------|----------------|
| 1 | RandomForestModel | `ae_logspec+vib_logspec` | 0.02000 | 0.03560 | Spectrogram |
| 2 | RandomForestModel | `ae_mel+vib_mel` | 0.02010 | 0.04830 | Spectrogram |
| 3 | RandomForestModel | `ae_spec+vib_spec+pp` | 0.02100 | 0.04250 | Spectrogram |
| 4 | LightGBMModel | `vib_wst` | 0.02250 | 0.03580 | WST |
| 5 | TrajectoryCNN | `vib_trajectory` | 0.02590 | 0.05650 | Other |
| 6 | BilinearFusionNetwork | `ae_features+vib_features+physics+pp` | 0.03580 | 0.04240 | Other |
| 7 | TabTransformerRegressor | `pp` | 0.04180 | 0.06720 | Other |

## Condition-level failure analysis

| Condition ID | Mean MAE (µm) |
|--------------|---------------|
| 7 | 0.23373 |
| 8 | 0.10733 |
| 10 | 0.04018 |
| 11 | 0.03428 |
| 9 | 0.02996 |

## Take-away for the paper

Transparent ML (`RandomForestModel / ae_logspec+vib_logspec`) holds the lowest MAE and outperforms the best DL model (`ResNetVibCNN / vib_spec`) by 0.00681 µm (34.0%). The paper should frame the contribution around physics-aware signal representations, transparent and interpretable models, and uncertainty-aware deployment rather than raw DL accuracy alone.