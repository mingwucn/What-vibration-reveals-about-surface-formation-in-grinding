# TASK-004 A · Local correspondence and fixed scores

The 13-block ridge MAE advantage survives every tested combination of disjoint adjacent swaps. Its small centred advantage can reverse. The large ridge deterioration on all 16 blocks survives the same perturbations. None of these hypothetical maps establishes a correct pairing, specimen continuity, or robustness to errors in training data.

## Equal-block results

Gain is earlyClock base minus nested. Brackets give exact attainable bounds when each scored block may use any of the 987 full maps. One map applies to both predictions within a block.

| Scope and split | Ridge MAE gain in nm | Bounds in nm |
|---|---:|---:|
| Core block | 2.020 | [1.861, 2.146] |
| Core rpm | 2.110 | [1.936, 2.242] |
| Core forward | 0.496 | [0.453, 0.581] |
| All block | −26.175 | [−26.222, −26.110] |
| All rpm | −20.405 | [−20.444, −20.367] |
| All forward | −37.885 | [−37.886, −37.885] |

- Core block centred MSE gains in nm² span −0.029 to 0.080 for ridge, −0.729 to 1.664 for forest and 1.472 to 4.477 for LightGBM. The original ridge gain is 0.022. Its forward centred gain remains negative throughout (−0.207 to −0.098).
- Under core block holdout, nested MAE ranks ridge, forest, LightGBM from best to worst throughout. The respective tree learners' gains over their own bases span −0.158 to 0.145 and −0.085 to 0.135 nm. Just one exchange in the whole cohort can reverse LightGBM's gain (−0.010 to 0.043 nm), while ridge still gains 2.008 to 2.031 nm. Forward nested forest remains first. One exchange can switch the forward order of nested LightGBM and ridge.
- Core forward ridge MAE gains with offsets −1 and +1 are 0.926 and 0.245 nm against matched identity gains of 0.395 and 0.731 nm. Each direction has its own 14-position support.
- Core forward uniform, base and nested schedules each checked 21 positions and missed all three highs under identity. Across full maps they remain tied at two or three misses. Core block identity misses were 19, 20 and 22 of 24 highs respectively. Base minus nested misses range from −3 to +3 in total under common full maps. These thresholds have no manufacturing tolerance interpretation.

## Method and files

Use EVD-018 earlyClock ridge fixed, forest ensemble, LightGBM 42, EVD-020 centred histories, EVD-024 schedules and EVD-025 archived linkage. Core excludes blocks 7–9. Block and rpm splits each have 195 core or 240 all targets. Forward has 105 core or 150 all targets after six eligible runs. Only held measurement indices at positions 6–20 change in memory. All inputs to forecasting and scheduling stay fixed. No probabilities are assigned to maps. The 75 block by split by scope instances reuse 16 underlying runs.

- `alignment_scenarios.csv` (991 rows) pairs ordered forecast and measurement positions. ID 0 is identity, 1–14 single swaps, 15–986 all remaining disjoint adjacent swaps. IDs 987 and 988 use forecasts 7–20 with identity and offset −1. IDs 989 and 990 use forecasts 6–19 with identity and offset +1. Offsets act on measurement indices. No wrapping.
- `alignment_by_run.csv` (445,950 rows) gives one score vector per model and map. MAE uses nm. Squared mean signed error and population MSE of centred errors use nm². Gains appear on nested rows. Ranks start at 1 for lowest MAE among learners with the same design.
- `inspection_alignment.csv` (222,975 rows) uses saved late3 90th percentile thresholds in nm and uniform or first-exceedance ridge checks restricted to overlapping forecasts. High means strictly above threshold. Delay counts forecast positions from first high to first checked high. It is blank for no_high and never (high present but undetected). No pooled delay or miss ratios are calculated.
- `alignment_bounds.csv` (2,268 rows) averages block scores or paired differences. Blank control means an absolute score. Differences are control minus candidate, including raw counts, so the sign for detected runs has the opposite desirability to misses. Multiply count means by blocks for totals. Each endpoint has a witness map vector in blocks_in_order. Pair differences precede extrema. For all_maps take each block extremum over IDs 0–986, single_each over 1–14 and up_to_one_each over 0–14. For one_total add the extremal change of exactly one swap in one block to the unchanged cohort total and divide by block count. Offset rows compare a fixed shift across blocks with the matched identity. Reversal flags a strict sign change versus matched identity. Ties use absolute 1e-9. For MAE within a design, ranks at identity and both endpoint witnesses list ridge, forest and LightGBM in that order. Pairwise contrasts test ranking reversals. Endpoints of different comparisons may require different maps.
- `invariance_checks.csv` (450 rows) reports maximum full-map changes in held mean and squared mean error, the MSE identity residual and the original centred comparison with EVD-020. That reference covers block and rpm only, so forward differences are blank.

## Checks and replay

All 20 inputs matched dispatch Git blobs, lengths and SHA-256. Fold membership, keyed measurements, selected bands, support, finite values, EVD-018 per-block scores, EVD-020 matched centred trajectories and errors, and EVD-024 identity outcomes passed. Core ridge MAEs reproduced 8.378 to 6.359 nm by block and 7.958 to 7.462 nm forward. Mean and squared mean invariance and MSE additivity passed absolute plus relative tolerance 1e-9. No discrepancies or missing required inputs.

Python 3.11.11, NumPy 2.1.3, Git. Copy `alignment.py` into an empty temporary directory and run `python3 -Bu alignment.py ROOT` there with ROOT pointing to a manuscript checkout containing the pinned files and dispatch Git objects. Outputs are written beside the script.
