# TASK-006 A · Contact versus progression without elapsed time

Removing target elapsed minutes does not reverse either primary MAE ranking. The joint model remains worse on both outcomes under both holdouts. It fails the criterion of improving both outcomes across both designs and populations. The one favourable aggregate comparison, all runs under speed holdout, depends on which runs are scored.

## Equal-run results

Cells show roughness MAE (nm) and vibration MAE (natural log RMS). Wins count runs where joint improves both MAEs over progression without elapsed time.

| Population and holdout | Original progression | Without elapsed | Joint | Wins |
|---|---:|---:|---:|---:|
| Core run | 7.696, 0.28787 | 7.334, 0.27207 | 8.738, 0.36560 | 4/13 |
| Core speed | 8.507, 0.38895 | 8.642, 0.39506 | 9.403, 0.41663 | 3/13 |
| All run | 63.038, 0.28919 | 61.064, 0.27089 | 47.594, 0.35031 | 5/16 |
| All speed | 57.001, 0.41069 | 53.813, 0.41147 | 46.798, 0.40722 | 4/16 |

- Removing elapsed time improves both core run scores but worsens both core speed scores. On core run holdout the joint MAE deficits of 1.404 nm and 0.09353 log RMS persist after every omission. Runs 2, 5, 12 and 16 individually favour joint on both outcomes against either progression model. Under core speed holdout the vibration deficit reverses when scoring omits 3, 4, 6, 11 or 14. Roughness still favours no-elapsed progression in each case.
- Including 7–9 changes the population and training data. Under run holdout joint gains 13.470 nm but loses 0.07942 log RMS against no-elapsed progression. Under speed holdout joint gains 7.015 nm and 0.004252 log RMS. Only runs 7, 13, 15 and 16 favour joint on both. Omitting any of 5, 7, 10, 12, 13, 15 or 16 reverses the mean vibration gain. Omitting 7 gives −0.051413 versus −0.05100 with original progression. Even before omission, all-speed vibration MSE favours no-elapsed progression by 0.005148.
- Joint has higher centred MSE than no-elapsed progression for both outcomes in all four comparisons, including every single-run omission. On core run holdout the joint model improves both centred scores only on run 13 against original progression and on 2 and 13 against the new control. On all-speed roughness the centred ranking changes from favouring joint against original progression to favouring the new control (35.806 versus 27.523 nm²).
- This tests one comparator at matched nominal progression. It cannot establish the excitation source, validate the force law, resolve disputed assignments or explain the inactive indentation bound. The observations are retrospective and repeated across comparisons. Omission ranges describe influence only.

## Replay and provenance

No equivalent five-column, two-outcome result was located in the retained bridge, joint or contact archives. The pass-5 forecasts have different support. New computation was confined to the specified two-output ridge and score comparisons. No new contact fit, simulation or raw signal use.

With Git history containing the dispatch and its archive, run from this directory using a clean dispatch checkout ROOT and an empty destination OUT.

    OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -Bu progression.py ROOT OUT

Linux x86_64, Python 3.11.11, NumPy 2.1.3, pandas 2.2.3. No random steps. The script checks the registered request, queue, inventory and sheets. All 17 pinned sources matched both commits and disk. EVD-012 supplies targets and saved predictions. EVD-022 and EVD-029 supply separate replay checks. No missing inputs, failed checks or protocol deviations.

- Exclude unpaired 1-01 from both outcomes, retaining original positions. Core excludes runs 7–9 (259 pairs), all uses 319. V is log of the norm of the three 5–10 kHz RMS channels, checked within 1e-12 absolute. Train only on the complement of the held run or rpm group. The 37 folds comprise 13 and 16 run folds plus four speeds in each population. Every held pass and target was matched to the archive.
- folds.csv gives keys and training transforms. Use wheel (m/s), workpiece rpm, programmed depth (µm), pass position and position × rpm in order. Fit in µm and log RMS. Standardize by training-pass mean and population SD, using one for zero SD. Centre each training outcome and solve the two-column system with identity penalty on slopes. The standardized intercept is the training target mean. Raw slopes and intercepts give the same predictions. The maximum scaled slope residual was 1.07e-15, below 1e-12. For each column divide the infinity norm of the penalized residual gradient (half squared-loss gradient) by ‖H‖∞ ‖β‖∞ + ‖rhs‖∞ where H = ZᵀZ + I. Check mean residual separately.
- predictions.csv contains 2,312 new held outcome rows. Multiply Ra by 1,000 for scoring. run_scores.csv gives 580 model/run/outcome rows. Error is observed minus predicted. MAE uses outcome units. MSE equals squared mean error plus centred MSE in squared units. Centre constants to exact zero. Magnitude and pattern are the squared RMS mismatch and twice the product of centred RMS values minus twice centred covariance. Calibration flags and ties refer to the matched archived joint selection on all rows.
- paired_effects.csv contains 928 run comparisons. Gain is reference error minus candidate error. Positive favours the candidate. No-elapsed minus original progression measures the advantage of elapsed time. summary.csv averages runs equally, even for speeds. IDs are space separated. Empty ID lists mean none. Exact signs determine wins and losses. Near flags include absolute changes at most 1e-9. Ranking change from progress applies only to no-elapsed versus joint and flags a sign change for either endpoint.
- omissions.csv gives 928 deletion comparisons with fits frozen. checks.csv records the replay including 464 components per earlier run table, 696 paired rows, all 1,044 EVD-029 endpoint pairs and 96 EVD-022 summaries. Exact selection and ties follow recorded order. All zero-slope predictions equal their training mean. Default tolerances are absolute plus relative 1e-9. Categorical and membership checks use exact equality.
