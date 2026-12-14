# TASK-006 B · Removing constant offsets leaves the ring behind both controls

The prescribed support-to-sensor path gave higher MAE and MSE than flat transmission and the measured training mean on every one of 406 held-run comparisons, before and after centring. Each of the 28 scenario, cohort and split combinations retained the same mean ordering under every single-run omission. Across these groups zero had the smallest mean MAE and MSE. Flat beat zero on 98 of 406 individual centred comparisons for MAE and on 98 for MSE. Comparisons reuse runs across scenarios and splits.

## Reference core equal-run MAE in dB

|Holdout|Convention|Ring|Flat|Zero|
|---|---|---:|---:|---:|
|Run|Original|2.699|1.069|0.977|
|Run|Centred|2.676|1.068|0.976|
|Speed|Original|2.656|1.113|1.027|
|Speed|Centred|2.638|1.110|1.025|

For the reference core run holdout, removing the offset reduced ring MSE from 13.187 to 13.016 dB². The remaining error comprised 5.831 dB² from RMS mismatch and 7.185 dB² from the pattern term. Flat gave 1.948 dB² in total and zero gave 1.633 dB². The ring's frequency-dependent discrepancy persists. In every group the ring had the largest mean of each squared component. Flat improved magnitude over zero but incurred a larger pattern term. Zero has zero pattern term by construction.

Both smallest centred mean ring MAE deficits occurred for loss04 on core speed holdout, 1.260521 dB against flat and 1.346059 against zero. The narrowest individual gaps occurred for loss04 on all runs holding out run 11, 0.068187 and 0.166219 dB respectively. Ring MAE there rose from 2.088 to 2.106 dB despite the offset correction. The smallest mean zero advantage over flat was 0.060999 dB for step25 on all runs holding out speeds.

The ring's centred magnitude error alone beat flat in 71 cases and zero in 88. The only cross-convention reversal involved this component on soft, all runs, holding out 20 rpm, run 11. Zero minus ring went from +0.011956 to −0.068781 dB². No group or omission changed ranking across conventions. No paired difference was within 1e-9 of zero. These descriptive comparisons leave the excitation source and actual mounting transfer unresolved. They test only the specified transmission path.

## Reproduction and scope

From this run directory, with a clean Git checkout at b0db780326c72b9987ca514f62da3381462fcfad including the archive history and a fresh output path, run

    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -B analyze.py /path/to/checkout /new/output

Use Linux x86_64, Python 3.11.11, NumPy 2.1.3 and pandas 2.2.3. No random steps. No equivalent centred return was found in the retained runs or registrations. This new arithmetic uses only EVD-019 spectra and the archived validation records. No fitting, simulation, signal processing or changes to prior runs. No protocol deviations. The script verifies all 18 inventory files against both revisions and disk and checks the four dispatch digests against the registry. The original arrays remain in the pinned archive. Reproduction builds both sets of contrasts in memory.

All seven scenarios use passes 1–5 including 1-01, without roughness filtering. Each covers 16 runs on the 2,001 integer frequencies from 1,000 through 3,000 Hz. Measured spectra were identical across scenarios. Relative power was finite, nonnegative and mean one per curve. Archived dB matched 10 log10 of relative power floored at 1e-12. Zero samples reached that floor, so there are no affected bins. The 70 checks.csv rows include power minima and hit counts with block and Hz locations if applicable.

Core excludes 7–9. All retains 1–16. Each training set excludes the held run (block) or every run at its speed (rpm). Membership and folds match the retained IDs. Subtract each channel's training mean separately at each frequency in archived dB. The measured contrast is x and the structural (ring), flat or zero contrast is y. Zero represents prediction by the measured training mean. Centring subtracts each vector's own arithmetic frequency mean, using its exact common value if constant. No measured offset enters a model curve.

## Audit and file guide

- Replay matched EVD-019 scores (1,218), EVD-021 scores (406), summaries (84) and reference arrays (58 × 2,001), and EVD-028 components (1,218) with zero maximum absolute numerical difference. Absolute and relative tolerances were 1e-9. TASK-004 C remains incomplete as recorded. Its raw reference core flat mean 2.3334982903152497 dB rounds directly to 2.333 dB. The 2.334 quote remains documented in TASK_004_RETURN.md.
- offsets.csv gives 1,218 x and y mean pairs, signed x minus y, its square and centred minus original changes. Original MSE equals centred MSE plus the squared difference to within 1.66e-14 dB². MAE has no such additive identity. Raw MAE refers to the EVD-019 comparison before contrasts.
- components.csv gives 1,218 rows per convention. For RMS a and b and cosine c, MSE equals (a − b)² plus 2ab(1 − c) within 1.96e-14 dB². Each convention has 812 defined cosines. The 406 zero candidates have blank cosine and zero pattern term. No positive RMS was at or below 1e-9 dB.
- summary.csv gives 84 equal-run means per convention, averaging cosines only where defined. paired_effects.csv contains 9,744 run differences and 672 mean comparisons. Gain is control minus candidate, positive for a candidate win. Exact signs determine wins, ties and losses. Near ties use absolute gain at most 1e-9 in the metric's units. Reversal means opposite signs across conventions.
- omissions.csv gives 9,744 equal-run means after dropping the indicated scored block, keeping training fixed. Fold, rpm and training IDs refer to the omitted block. omission_reversal compares the reduced and full means. Omissions describe influence without providing sampling intervals.
