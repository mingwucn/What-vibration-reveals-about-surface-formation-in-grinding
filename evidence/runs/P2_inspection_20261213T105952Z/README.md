# TASK-003 · H1 and RQ-004 · Inspection after pass 5

Early vibration did not reduce misses in the primary retrospective comparison. At the training 90th percentile, core forward ridge with earlyClock and the first-exceedance rule scheduled positions 8, 13 and 18 for both base and nested on every run. Uniform did the same. Each spent 21 checks on 105 targets, missed all three high passes (0.429 misses per run), and detected zero of one affected runs. Delay is undefined for all three strategies. The six other runs had no highs. Removing any one of those six from scoring leaves the tie. Removing block 1 leaves no highs and makes detection unevaluable. No omission shows an advantage.

| Forward rank | Block | Threshold (nm) | High positions | Misses per strategy |
|---:|---:|---:|---|---:|
|10|16|107.62|none|0|
|11|6|107.32|none|0|
|12|5|107.20|none|0|
|13|4|107.20|none|0|
|14|2|106.66|none|0|
|15|3|106.52|none|0|
|16|1|106.04|7, 10, 11|3|

## Sensitivities

- At the same three checks and percentile, nested ridge missed 22 of 24 core block highs against 20 for base and 19 for uniform. On core rpm holdout it missed 30 of 37 against 29 and 30. The all-scope forward split had no highs at this percentile.
- At the 80th percentile on core forward, first-exceedance ridge nested missed 8 of 9 against 7 for both controls. In the one jointly detected run its delay rose from 1 to 6 passes. Maximum-forecast ridge gave identical base and nested schedules throughout this comparison. With first exceedance the forest reversed the ridge direction (7 misses versus 8 for base, tying uniform), while LightGBM tied its base at 8. On all forward at this percentile ridge nested went from one extra miss versus base at three checks to two fewer at five, tying uniform at five.
- With five total checks at the primary percentile on core forward, uniform and both first-exceedance ridge base and nested missed one of three highs and detected block 1 immediately. Both stylus designs spent four checks early and missed all three. Ranking by the maximum instead of first exceedance also missed all three for ridge base and nested.

## Replay and definitions

Copy `inspection.py` to an empty directory and run `python3 -B inspection.py ROOT` there with the dispatch manuscript checkout as ROOT. Standard library only. The script checks the pinned EVD-018 files, six-band memberships across both clocks, train/test separation, complete pass keys, repeated measurements and forward prefixes using the archived acquisition ranks. The first six all-scope runs precede all forward tests. Their internal order is unnecessary. Core excludes blocks 7–9. Grouped splits cover 13 core or 16 all runs (195 or 240 targets), forward 7 or 10 after six eligible runs (105 or 150 targets). Reconstructed core ridge MAEs match the saved summary in nm, base to nested, 8.378 to 6.359 for block and 7.958 to 7.462 for forward.

Each threshold linearly interpolates the sorted training measurements at zero-based index (N−1) times 0.9 or 0.8, using each block-row pass at positions 6–20 once. High means strictly above. Freeze schedules at pass 5 using equal consecutive windows, one check per window. Uniform takes the midpoint, first takes the earliest forecast strictly above threshold or the midpoint if none, and max takes the largest forecast with earliest ties. Only scoring uses late test measurements.

Base includes settings, progression, acquisition order and early cadence. Nested adds early vibration. Stylus adds mean roughness at 2–5 to base and stylusPlus includes both additions. Ridge index/base omits order and cadence but retains progression. No pure settings-only forecast exists. Tree sensitivities use saved LightGBM seed 42 and forest ensemble with the same ridge-selected band. These campaign-specific quantiles are sensitivity thresholds without a manufacturing tolerance. Sparse events, disputed assignments in all and repeated use of the same observations limit generalization. No fitting or prospective validation was performed.

## Reading the CSVs

- `inspection_schedule.csv` contains 171,000 pass rows with nm values and binary flags. Uniform has no forecast. `inspection_runs.csv` contains 11,400 run rows. A miss is an unchecked high. Delay counts positions from first high to first checked high, blank for never detected or no high.
- `inspection_summary.csv` contains 12,312 rows. Blank omitted_block gives full scores. Each other row excludes one run from scoring only. Mean misses weights runs equally, including zero-high runs. Mean delay uses detected runs alone. Missed runs have highs but no detected high. No-high-only subsets retain raw counts and are marked unevaluable.
- late1, late3 and late5 equalize late checks only, charging four additional early checks for either stylus design. total5 equalizes total cost at five per run. Deltas subtract uniform or the same learner's earlyClock base under the same budget and forecast rule. For stylusPlus the stylus comparison also isolates vibration. Delay differences average paired differences only on jointly detected runs. Blank differences are undefined or inapplicable. Schedule agreement compares late positions only.
