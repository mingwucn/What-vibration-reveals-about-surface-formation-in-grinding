# H2 · Do differences between spectra follow the loaded ring response?

Removing the training runs' shared spectral shape left **larger errors for the ring than for either control on every held run**. Thus a common frequency-dependent discrepancy alone cannot explain the earlier failure. In this campaign, using the other runs' average measured shape gave the lowest average error. The specified structural response does not explain the observed changes between settings. The result leaves the source of the peaks and the actual transfer to the fixture sensor unresolved.

## Reference calculation

Mean absolute error in dB across 2,001 frequencies, averaged with equal block weights. Lower is better. The primary cohort excludes blocks 7–9. The sensitivity cohort includes them.

| Cohort | Held group | Blocks | Structural | Flat | Zero difference |
|---|---|---:|---:|---:|---:|
| Primary | Block | 13 | 2.699 | 1.069 | 0.977 |
| Primary | Workpiece rpm | 13 | 2.656 | 1.113 | 1.027 |
| All | Block | 16 | 2.799 | 1.025 | 0.956 |
| All | Workpiece rpm | 16 | 2.827 | 1.047 | 0.985 |

For primary block holdout, flat minus structural MAE was −1.629 dB. The range after omitting one scored block was −1.743 (omit 11) to −1.486 (omit 1). Zero minus structural MAE was −1.722 dB, ranging from −1.834 (omit 11) to −1.586 (omit 1). Flat transmission did beat zero in blocks 10 and 15 for both primary splits. Including all runs adds blocks 7, 8 and 9 to those wins. Thus the small average advantage of zero over flat varies by run.

## Sensitivities

Structural differential MAE in dB for each archived change to the reference case. All scenarios were retained and none was selected on held runs. No change reversed the structural losses to either control in any block, split or cohort.

| Change | Primary block | Primary rpm | All block | All rpm |
|---|---:|---:|---:|---:|
| Loss factor 0.01 | 2.885 | 2.833 | 2.985 | 3.013 |
| Loss factor 0.04 | 2.418 | 2.388 | 2.517 | 2.545 |
| Support 1,000 N/mm | 4.152 | 4.078 | 4.241 | 4.297 |
| Support 100,000 N/mm | 3.645 | 3.577 | 3.739 | 3.787 |
| Mesh 3 mm | 2.699 | 2.656 | 2.799 | 2.827 |
| Model spacing 25 Hz | 2.680 | 2.638 | 2.782 | 2.808 |

## Calculation and checks

Use EVD-019's normalized dB curves from early passes 1–5, including 1-01. The reference uses 0.02 loss, 10,000 N/mm supports, a 2 mm mesh and 12.5 Hz model spacing. The measured and two archived model curves share the integer grid from 1,000 through 3,000 Hz. At each frequency subtract the arithmetic training-block mean from the held curve, separately for measured, structural and flat values. Exclude the whole held speed in rpm folds. The zero-difference predictor is zero in these coordinates and equals the average training measurement on the original dB scale. Take the mean absolute deviation of each predicted difference from the measured difference across frequency within the held block. Bins and overlapping folds do not represent independent runs.

All 1,218 original archived comparisons and training sets reconciled, including primary block MAEs of 9.104 dB for the original structural path and 2.333 dB for flat. Differential errors also matched the equivalent calculation on held measurement-minus-model errors minus the mean training error within 1e-11 dB. No fitting, simulation, waveform extraction, signal rescaling or frequency adjustment was performed. No missing inputs or failed checks.

## Reproduction and plot inputs

Copy h2.py to a fresh directory, then run python -B h2.py ROOT there with ROOT the path to the manuscript checkout. NumPy and pandas are required. The four output files are written alongside the script.

- spectral_differences.csv contains the 116,058 reference-case bin rows. Plot each delta against hz for a single cohort, split and block. The zero curve is identically 0 dB.
- h2_scores.csv gives all 406 block comparisons, including fold, workpiece rpm, training IDs, original path errors, differential errors and paired gains. Fold identifies a block or a workpiece speed in rpm according to split.
- summary.csv contains equal-block scores in dB, wins, losses, ties and omission extrema with IDs. Positive gain means the candidate reduced error relative to the control. Wins are strict.
- omissions.csv gives every leave-one-scored-block-out gain. Omissions change the averaging set only. The ranges measure sensitivity to block inclusion and have no confidence-interval interpretation.
