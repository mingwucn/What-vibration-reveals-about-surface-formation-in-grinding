# TASK-004 B · Why does the pass-5 result reverse?

The largest part of the ridge reversal appears on the **same 13 held runs**. Under block holdout with early timing, the core base and nested MAEs were 8.378 and 6.359 nm. With the all-cohort forecasts on those same test IDs they rose to 37.504 and 65.714 nm. Scoring all 16 yielded 50.075 and 76.250 nm. The gain is base minus nested. All 13 common folds changed selected band across cohorts. Training membership, inner selection and predictions change together, so we cannot assign the loss to any one change.

| earlyClock MAE gain (nm) | C, core | U, all on common | X, all on 7–9 | All 16 | U − C |
|---|---:|---:|---:|---:|---:|
| Block, ridge | 2.020 | −28.210 | −17.359 | −26.175 | −30.230 |
| Block, forest | −0.033 | 0.411 | −0.580 | 0.225 | 0.443 |
| Block, LightGBM | 0.020 | −0.049 | 0.667 | 0.085 | −0.069 |
| Speed, ridge | 2.110 | −22.128 | −12.937 | −20.405 | −24.237 |
| Speed, forest | 0.036 | −10.591 | 23.456 | −4.207 | −10.628 |
| Speed, LightGBM | −0.032 | 0.036 | 0.231 | 0.072 | 0.068 |

For ridge under block holdout, all minus C was −28.195 nm. The common contribution 13/16 × (U − C) was −24.562 nm and the additional contribution 3/16 × (X − C) was −3.633 nm. The common change ranged from −37.301 to −14.149 nm under single scoring omissions. Block 12 lost 223.202 nm of gain, while block 15 gained 54.627 nm. Among the three extra blocks only block 8 benefited. Earlier linkage checks show conflicting settings on rows 158–162. The decomposition cannot resolve the assignments.

Chronological tests shared blocks 16, 6, 5, 4, 2, 3 and 1 in acquisition order. Blocks 13–15 were all-only tests. On the common seven, earlyClock ridge gains changed from 0.496 to −43.707 nm. Core improved in three runs, and its omission range was −1.047 to 1.530 nm. Forest changed from −0.367 to 5.904 nm and LightGBM from −1.425 to −0.423 nm. No 13/16 weighting applies.

## Timing, controls and trajectory

- On core block holdout, adding timing raised ridge base MAE by 1.367 nm and lowered nested MAE by 0.635 nm. The nested gain rose from 0.018 to 2.020 nm. Nine of 13 folds changed selected band. LightGBM went in the opposite direction, from 1.098 to 0.020 nm gain. Forest moved from −0.276 to −0.033 nm.
- Core earlyClock forest MAE went from 7.320 to 7.353 and LightGBM from 7.826 to 7.806 nm. Both gains changed sign under scoring omissions. Adding vibration to the early stylus design increased average MAE by 0.163, 0.324 and 0.076 nm for ridge, forest and LightGBM respectively.
- Ridge core block MSE gain was 39.959 nm², including 39.937 in squared mean error and 0.022 in centred error. Across 16 blocks the mean component deteriorated by 6174.746 nm² while centred error improved by 0.026. Forest improved core centred MSE by 0.670 despite its MAE loss. LightGBM improved centred MSE by 2.962 while losing 2.915 on squared mean error. These are squared-error identities. They cannot partition MAE. Remainder includes any curvature and does not identify surface defects.

## Protocol and CSV guide

Each scored block has the same 15 positions 6–20. Core excludes 7–9. Block and rpm splits each have 195 core or 240 all targets. Forward begins after six eligible runs, giving 105 or 150 targets. The two clocks are index (settings and planned progression) and earlyClock (also acquisition rank and early cadence). The four designs are base, nested (adds a training-selected vibration band), stylus (adds mean Ra over passes 2–5) and stylusPlus (both additions). All learners use the archived ridge band selection. We retained ridge fixed, forest ensemble and LightGBM 42. Each average weights scored blocks equally. Repeated predictions, folds and passes do not add independent runs.

- **learner_components.csv** has 1,800 held vectors. Fold is the held block, rpm or acquisition rank. Archive fold retains the source numbering. Rank is blank for 7–9 because the pinned core rank table omits them. Forward lists establish those three among the first six. Training and test IDs, keys and selected bands are explicit. Chosen Hz records the fold choice even for designs using no band. Band Hz records actual use. Signed error is observed minus predicted in nm. For error vector e, mean_nm2 is its mean squared after averaging. Within_nm2 is mean squared centred error. Project centred error onto positions −7 through 7. Mean squared projection and mean squared residual give slope and remainder in nm².
- **trajectory_contrasts.csv** has 12,600 paired rows. Gain is control minus candidate. **timing_contrasts.csv** has 12,600 rows. For scores the timing effect is index minus earlyClock. For gains it is earlyClock gain minus index gain. Band change flags compare the fold choices.
- **common_run_comparison.csv** has 14,112 rows pairing by block and fold. Deltas equal all minus core. Blank core fields and differences indicate unmatched tests. **cohort_decomposition.csv** has 1,008 aggregate rows covering individual scores and gains. Forward leaves the grouped-only terms blank. Deleting a block from all minus C removes it wherever scored, adjusting weights accordingly. Other omission ranges pertain to the stated subset.
- **influence_summary.csv** has 3,024 rows. Level denotes a score or gain, timing denotes the effect defined above. Positive and negative paired error gains denote wins and losses. Signed error contrasts indicate bias direction only. Counts for unpaired levels describe signs only. Absolute values up to 1e-9 count as ties. Raw estimates retain floating point precision. Switch IDs apply to timing comparisons only. Omit IDs identify extrema, taking the first on a tie. Delete one scored block without refitting. Ranges are sensitivities without interval coverage.

## Verification and replay

Copy generalization.py to an empty temporary directory and run `python3 -Bu generalization.py ROOT` there with ROOT the manuscript Git checkout containing dispatch and baseline objects. Tested with Python 3.11.11, NumPy 2.1.3 and pandas 2.2.3. No producer execution, fitting, inference, relabelling or new simulation.

All 19 job pins matched Git and working bytes, size, blob and SHA-256. Checks covered unique pass identities, finite observations and predictions, repeated measurements against EVD-025, band minima among six training scores, disjoint folds, forward training prefixes and component identities. Reconciled all 1,800 selected EVD-018 block scores and 720 summary comparisons, 264 overlapping EVD-017 block scores and 120 summary contrasts, and 348 EVD-020 forecasts with 5,220 aligned centred pairs. EVD-017 later target time is outside the pass-5 comparison. Quoted MAEs matched at displayed precision. Identities passed at 1e-9 absolute plus relative tolerance. No missing inputs or unresolved discrepancies.
