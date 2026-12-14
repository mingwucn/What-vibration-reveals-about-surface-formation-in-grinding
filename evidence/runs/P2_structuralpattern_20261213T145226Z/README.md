# TASK-004 C · Magnitude and spectral pattern

**Incomplete due to one quoted summary discrepancy.** In the reference case, the 13 primary blocks gave a raw flat MAE of 2.3334982903152497 dB. Direct rounding to three decimals gives **2.333 dB**, consistent with EVD-021. The handoff and EVD-019 README quote 2.334 dB. Both the original archived scores and the replay from spectra give the same unrounded value. The raw structural MAE rounds to 9.104 dB as requested. No input is missing. All tables retain the original arithmetic.

## What differs across runs?

The reference structural model exaggerates the size of the changes and aligns poorly with their frequency pattern. On core block holdout, average measured contrast RMS was 1.210 dB, versus 3.319 dB structural and 0.170 dB flat. Structural cosine was negative for blocks 10, 12, 13 and 14. The average was close to zero. The following entries are equal-block means for the reference scenario. MAE columns are in dB. The last three columns partition **structural squared error** in dB².

| Cohort | Held group | Structural MAE | Flat MAE | Zero MAE | Structural cosine | Magnitude | Pattern | MSE |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Core | Block | 2.699 | 1.069 | 0.977 | 0.0345 | 5.900 | 7.287 | 13.187 |
| Core | rpm | 2.656 | 1.113 | 1.027 | 0.0486 | 5.406 | 7.308 | 12.713 |
| All | Block | 2.799 | 1.025 | 0.956 | −0.0213 | 5.952 | 7.954 | 13.906 |
| All | rpm | 2.827 | 1.047 | 0.985 | −0.0148 | 6.017 | 8.272 | 14.288 |

Across all seven scenarios, both controls beat structure in MAE and MSE on every scored block. Omitting one scored block kept the core block reference MAE gain versus flat between −1.743 and −1.486 dB. Yet structure had smaller magnitude error than flat on blocks 11 and 14 in that comparison. Flat beat zero in MAE on blocks 10 and 15 in both core reference splits. Pattern error exceeded magnitude error for the reference structure, while the soft and stiff scenarios reversed that ordering on core block holdout. The pattern term depends on both magnitudes as well as cosine. These results concern differences in normalized dB shape. They cannot identify physical sources, missing fixture dynamics or absolute acceleration.

## Arithmetic and verification

Use EVD-019 normalized dB values from passes 1–5, including 1-01, on the 2,001 integer frequencies from 1,000 through 3,000 Hz. Core excludes blocks 7–9. All retains 16. For each curve separately subtract the per-frequency mean over all other blocks or all other speeds in the cohort. Hold out entire rpm groups for the latter. Retain all seven scenarios unchanged. The zero contrast represents the average measured training shape. No further centring, fitting, shifting, response calculation or parameter selection is performed.

Let x denote the measured contrast and y a candidate contrast on the same grid. Their RMS values are a and b. For cosine c, MSE equals (a−b)² + 2ab(1−c). The first term measures magnitude discrepancy and the second measures pattern discrepancy. A zero vector leaves cosine undefined (blank) and sets pattern error to zero. All 812 nonzero model comparisons have defined cosine. The 406 zero controls have undefined cosine. Compute MAE independently. Report mean cosine over defined blocks and mean components over all blocks.

Verified the ten input identities, keys, grid, normalization, units, finite data, folds and training IDs. All 1,218 raw scores, 406 EVD-021 block comparisons and 116,058 reference grid rows reproduced with zero maximum absolute MAE or array discrepancy. Matched 84 archived gain summaries including omitted-block extrema. Maximum absolute RMS identity residual was below 2.0 × 10⁻¹⁴ dB². Verification uses absolute and relative tolerances of 10⁻⁹. No changes were made to frozen evidence.

## Replay and table guide

Copy only `structure.py` into an empty private directory and run `python3 -Bu structure.py ROOT` there with ROOT the manuscript Git checkout containing the dispatch and archive commits and their original input bytes. Tested with Python 3.11.11, NumPy 2.1.3, pandas 2.2.3 and Git. The script writes the five tables beside itself and prints the quoted discrepancy. Successful table generation leaves the explicit failed quote check in place.

- `spectral_components.csv` gives 1,218 candidate rows with membership and within-block quantities. Raw zero MAE uses the empirical training mean in original coordinates.
- `spectral_alignment.csv` gives 84 equal-block summaries. Cosine is the mean of block cosines. ID lists identify negative alignments.
- `spectral_contrasts.csv` gives 4,872 paired block differences. Gain is control error minus candidate error. Omitted gain excludes the indicated block from scoring only.
- `structural_scenarios.csv` gives 336 summaries by scenario, cohort, split, model pair and metric, including strict win, loss, tie, extrema and sign reversal IDs. Empty ID lists indicate no matches. Omission bounds describe sensitivity. Overlapping folds and bins provide no independent replicates.
- `identity_checks.csv` gives 1,218 replay and identity checks. Reference grid discrepancies are blank outside the reference scenario. The single failed cohort-level quote is repeated on its contributing core flat reference rows under both splits. Other quote fields are inapplicable and blank.
