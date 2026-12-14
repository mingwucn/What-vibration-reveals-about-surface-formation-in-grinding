# H1 · Early prediction and the course of smoothing

**No vibration-augmented learner consistently improved on both its own baseline and the physical histories.** Early vibration did help LightGBM track the centred trajectory. The retained-ring comparator still had a smaller average centred error in both primary splits. These retrospective results leave the mechanism of smoothing unresolved.

## Equal-block centred MSE in nm²

Lower values indicate closer agreement with the observed changes over passes 6–20. Each cohort and split has its own archived predictions. The last two rows use later timestamps, so they cannot serve as pass-5 forecasts.

| Method | Primary block | Primary rpm | All block | All rpm |
|---|---:|---:|---:|---:|
| Zero centred change | 28.222 | 28.222 | 35.794 | 35.794 |
| Ridge base | 19.499 | 23.271 | 22.997 | 24.028 |
| Ridge nested | 19.477 | 23.173 | 22.971 | 24.037 |
| Forest base | 20.904 | 23.435 | 37.803 | 38.987 |
| Forest nested | 20.234 | 21.362 | 36.676 | 35.231 |
| LightGBM base | 24.453 | 24.992 | 27.694 | 30.117 |
| LightGBM nested | 21.492 | 22.339 | 26.961 | 29.107 |
| Accumulated turns | 20.599 | 20.738 | 24.357 | 24.176 |
| Retained-ring relaxation | 18.937 | 19.110 | 23.080 | 22.619 |
| Retrospective heat | 19.250 | 21.218 | 22.953 | 25.052 |
| Retrospective heat with load | 19.423 | 18.820 | 25.430 | 23.717 |

## Interpretation for Sections 4.1 and 5.1

Under primary block holdout, nested ridge reduced absolute MAE from 8.378 to 6.359 nm. Of the 39.959 nm² reduction in MSE, 39.937 came from squared error of the run mean. Centred MSE improved by just 0.022 nm² in aggregate, with five block wins. The early descriptor enters the additive model as a constant within each block. Adding it can also change the coefficients of progression when training the model.

The nested forest improved its primary centred MSE by 0.670 nm² over base. Removing one scored block gives a gain range of −0.532 to 1.350. Both ridge and forest beat turns on average in this split, but either gain can reverse after a single omission. The forest beat relaxation on seven blocks yet lost on average. In primary speed holdout every nested learner had larger centred MSE than both turns and relaxation. The relaxation advantage over each nested learner survived every single-block omission there.

LightGBM gained 2.962 nm² over its own primary block baseline, with eight wins and deletion gains of 1.756 to 3.549. Speed holdout gave a 2.653 nm² gain with ten wins. Improved trajectory shape can coexist with worse run-level prediction. In primary block holdout, LightGBM squared run-mean error rose by 2.915 nm², nearly cancelling the trajectory gain. An early signature can interact with progression in the trees. The test cannot show that it senses an unexpected individual pass.

In the 16-block sensitivity, nested ridge narrowly beat relaxation in block holdout by 0.109 nm². Omitting block 13 reversed that comparison. Relaxation regained the advantage in speed holdout. The all-block forest with vibration was worse than zero under block holdout. Retrospective heat with load gave the smallest primary speed-holdout error, but its timing advantage and the similar errors of competing histories preclude thermal attribution.

## Protocol and files

Use Python with NumPy and pandas. Copy h1.py into a fresh output folder and run python -B h1.py ROOT there, where ROOT is the dispatch checkout. The script checks the archived data hashes and performs arithmetic only.

- EVD-018 supplies earlyClock absolute predictions in nm, including only forest ensemble, fixed ridge and LightGBM seed 42. Base excludes vibration and nested adds the archived ridge-selected early band. EVD-007 supplies 10 s change predictions from turns, ring, heat and heat_load. Multiply its actual and predicted changes in µm by 1,000. The original early measurement reference is common within each block.
- Match state full to forecast all by membership. Core excludes blocks 7–9. The join uses scope, split, numerical held group, block and pass key. Block folds omit the run and rpm folds omit the entire workpiece speed. Each method supplies 15 unique passes per block, 195 primary or 240 sensitivity per split. In alignment.csv the blockwise difference between absolute Ra and measured change has maximum within-block range below 6 × 10⁻¹⁴ nm.
- trajectories.csv holds centred values in nm for direct plotting, including the zero curve. Subtract each predicted series' own 15-pass mean and each observed series' own mean only at scoring. The constant-offset check permits one common centred observation for all methods. h1_blocks.csv gives the mean squared centred residual per block. h1_scores.csv contrasts methods against zero, forecasts against each history, and nested models against their matched base.
- forecast_blocks.csv and forecast_scores.csv keep original absolute forecast errors separate. Signed error is measured minus predicted. The squared mean and population centred components sum to MSE. All summaries use equal block weight. Gain equals reference error minus method error. Strict positive values count as wins. ID lists are space separated. Min and max deletion gains record the omitted block IDs for each extreme, without retraining. These ranges quantify sensitivity to the scored runs only.
