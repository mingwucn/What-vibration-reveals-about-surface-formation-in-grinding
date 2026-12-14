# Feature Provenance Audit Note

## Status

Pre-computed intermediate files exist in `data/intermediate/`:

- `*_physics.npz` — 11 time-series physics indicators per sample
- `*_spec.npz` — AE & vibration spectrograms
- `*_features.npz` — 20 scalar time-domain statistics per sample

## Audited generation logic

### 1. Time-domain features (`*_features.npz`)

Generation script: `scripts/extract_time_domain_features.py` and
`scripts/extract_time_domain_features_mp.py`

Per-sample statistics:
- AE narrow/broad band: RMS, kurtosis, skewness, crest factor
- Vibration x/y/z: RMS, kurtosis, skewness, crest factor

No global statistics or target values are used.

### 2. Physics indicators (`*_physics.npz`)

Generation logic: `src/grinding_physic_fusion/data/dataset.py` (aggregation) and
`notebooks/05_indicator_design/01_physics_feature_calculation.ipynb` (derivation)

Per-sample time-series indicators are aggregated to 44-D vectors (mean, std, max, min
over time windows). Indicators are derived from fixed physics models and process
parameters, not from the target roughness values.

### 3. Spectrograms (`*_spec.npz`)

**Generation script not found in version control.** The spectrograms were pre-computed
before this audit and are consumed as-is by `src/grinding_physic_fusion/data/dataset.py`.

Known parameters from `notebooks/00_dataset_description/01_dataset_exploration.ipynb`:

| Property | AE | Vibration |
|---|---|---|
| Raw sampling rate | 4.0 MHz | 51.2 kHz |
| Time window | ~5 ms | ~5 ms |
| Time frames | 47 | 13 |
| Approx. frame duration | ~106.4 µs | ~8320 µs |
| VIB hop_length | — | 426 samples |

Observed shapes:
- AE spec: `(2, 300, 47)` — 2 channels (narrow/broad), 300 frequency bins, 47 time frames
- VIB spec: `(3, 257, 13)` — 3 channels (x/y/z), 257 frequency bins, 13 time frames

**Recommendation:** Locate and commit the original spectrogram-generation script, or
write a replacement from the parameters above. Until then, all claims that depend on
spectrograms carry a medium uncertainty from unauditable preprocessing.

## Provenance policy going forward

All newly generated intermediate files should include a `provenance` field:

```python
np.savez(
    out_path,
    data=array,
    provenance={
        "source_file": str(source_path),
        "generation_script": "scripts/generate_spectrograms.py",
        "git_commit": "<hash>",
        "timestamp": "<iso>",
        "uses_global_statistics": False,
        "uses_target": False,
    },
)
```
