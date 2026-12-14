# XYZ exploratory check · pass 3-01

Use python plot.py OUTPUT with an existing directory. xyz.npy is float64 [X,Y,Z] × 8 successive nominal turns × 32 bins, in recorded RMS units. Each heatmap and polar view uses the same values. Relative colour is 100 × (RMS / axis median − 1). The centre is the first turn. Arbitrary zero at central-window start. No shaft index or verified mounting orientation. The 5–10 kHz band was selected retrospectively. Pass 3-01 repeats the EVD-002 example without pattern screening. No absolute phase comparison between passes.

The 51.2 kHz TDMS signal uses the central eight seconds and a sixth-order zero-phase Butterworth bandpass. controls.csv compares the Pearson correlation of the first four versus final four mean profiles to the median of 99 independent turn shifts and a +5% speed fold using eight complete turns. Strong repeatability does not identify a shaft or surface location. Z envelope cross-checked against EVD-003 band.npy. No mechanical decoupling implied.

blocks.csv holds 16 equal-weight block medians from 319 passes, wheel m/s, workpiece rpm, depth and Ra in µm. Spearman correlations of workpiece rpm, wheel speed and depth with median Ra are −0.558, 0.012 and −0.279. Without disputed blocks 7–9 they are −0.819, 0.205 and 0.000. Removing any further single block leaves the rpm correlation between −0.885 and −0.774. These are marginal comparisons with co-varying settings. No matched rpm-only contrast.

Proposed fig:p2-xyz-polar for review. No existing label changed. See EVD-003 candidates.csv for axis-specific roughness comparisons. Check actual rpm, sensor mounting, cut boundaries and pass chronology before physical interpretation.
