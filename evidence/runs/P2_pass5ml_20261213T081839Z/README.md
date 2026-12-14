# Matched forecasts at the end of pass 5

The benefit of adding early vibration depends on the learner and clock. Primary block holdout MAE in nm, 13 blocks and 195 targets, with the early clock follows. Lower is better.

| Learner | Base | Fixed 1–3 kHz | Fixed 5–10 kHz | Ridge-selected | Stylus | Stylus plus selected |
|---|---:|---:|---:|---:|---:|---:|
| Ridge | 8.378 | 5.202 | 6.832 | 6.359 | 5.325 | 5.488 |
| Forest ensemble | 7.320 | 7.546 | 7.604 | 7.353 | 5.774 | 6.098 |
| LightGBM | 7.826 | 7.893 | 7.820 | 7.806 | 6.177 | 6.253 |

For ridge the selected-band MAE gain survived each single-block omission. For both tree methods the deletion range crossed zero. Early stylus readings helped all three baselines. Adding vibration to stylus increased average error for all three here. The selected band is common to all learners and favors the ridge selection criterion. Fixed bands are retrospective comparisons.

Ridge reduced squared run-mean error by 39.937 nm² and centered error by 0.022. The forest reduced these by 6.012 and 0.670 nm² despite a slightly higher MAE. For LightGBM the centered gain of 2.962 nm² almost exactly offset a 2.915 nm² increase in squared run-mean error. An early summary can interact with progression in a tree. It cannot observe an unforeseen later pass.

Under speed holdout the selected-band MAEs changed from 8.870 to 6.760, 8.677 to 8.641 and 8.818 to 8.850 nm in table order. Chronological comparisons gave 7.958 to 7.462, 6.249 to 6.617 and 6.012 to 7.437 nm on seven blocks. Only three chronological ridge blocks improved. Without the clock, LightGBM improved from 8.752 to 7.654 nm on primary block holdout (deletion gains 0.401 to 1.623). Including disputed blocks 7–9 changes the early-clock block comparison substantially. Ridge deteriorated from 50.075 to 76.250 nm. The forest changed from 32.979 to 32.754 and LightGBM from 29.039 to 28.954 nm. Treat results as conditional on the campaign and historical assignment.

## Protocol and replay

Copy the three Python files into a fresh directory. Run python -B benchmark.py ROOT then python -B audit.py ROOT with ROOT the manuscript checkout. Use single-thread BLAS, OpenMP and MKL. Ten workers process independent jobs. No tuning. See benchmark.py for exact learner settings. Trees use unscaled data and a single thread each. The server used isolated cffi 2.1.1 for a PyArrow import dependency. All three learners completed.

Predict positions 6–20 using nominal settings, position and position times rpm. earlyClock adds rank over all 16 blocks and elapsed minutes at pass 5 divided by four. index omits both. For each band average early log vector RMS and two orthogonal log ratios over passes 1–5 including 1-01. Stylus averages positions 2–5 in nm. Block and rpm splits withhold entire groups. Forward starts after six eligible runs. Only training data enter standardization, fits and inner selection. Inner folds omit one training rpm or one training block for block and forward evaluations. Minimize equal-block MAE with ascending numeric band edges breaking ties. Apply the same choice to nested and stylusPlus.

Selection records all six scores per outer fold, cohort and clock plus training and test IDs. Fold is block ID, rpm or original acquisition rank. archive_fold follows the zero-based block convention of inner.csv. Predictions contain 81,000 rows including individual forest seeds. Use ensemble for the primary forest result. Errors are measured minus predicted. The by_block file gives population squared mean and centered components summing to MSE. Summary uses equal block weights. Positive gain is control minus candidate, signed_nm is a directional change only. worst_block minimizes gain. min_delete and max_delete omit each scored block once without refitting. These are sensitivity ranges. Archive checks passed before fitting trees, including all 13,500 ridge predictions, 648 inner scores and 150 block selections across the two clocks. No missing combinations.
