# MSSP · Does early vibration identify the operating block or track individual passes?

[Figures](mssp.pdf) · [Study design and exploratory extensions](design.md) · [Replay and file guide](replay.md)

## Main conclusion

Within this grinding campaign, most of the predictive benefit of early vibration came from estimating a block's typical roughness. The measured signals distinguished blocks even among those sharing a nominal workpiece speed. The tests found little evidence for reliable tracking of individual deviations around the progression of a block. This conclusion concerns these measurements, features and learners. A block combines settings, specimen, mounting, wheel history and chronology. No independent repetition of a complete setting separates them.

The primary set includes 13 blocks, excluding the disputed 7–9. The prediction target is always passes 6–20, or 195 primary observations. The first five vibration records of each test block are available without test roughness. Settings, position, position times workpiece rpm and elapsed minutes are available at prediction. Interpretation is conditional on the historical pairing of rows. All analyses are retrospective. Nested validation limits feature selection leakage but cannot undo prior exposure to the campaign.

## Where the error reduction comes from

For each held block the average squared error equals squared error of its mean plus the variance of its pass errors. We average these components across blocks with equal weight. The first tells us whether the predictor gets the block level right. The second measures the mismatch in trajectory after removing the level, including smooth trends.

- Of the observed Ra variance on these 195 passes, 73.1% lies between blocks. Including all 16 gives 99.3%, illustrating how the disputed blocks change this question.
- In the primary 5–10 kHz test, the five-pass vibration summary reduces MAE from 7.425 to 6.360 nm. Squared block mean error falls from 60.89 to 39.59 nm² while within-block error rises from 19.96 to 20.92 nm². Adding current deviations gives 6.360 nm and 21.82 nm² within. Directional balance alone gives 6.492 nm versus 7.799 for total level alone. Held-speed MAE with balances alone is 7.291 versus 8.136 baseline. Combining all three gives 8.510. The representation matters.
- In the exploratory nested procedure the training folds select 1–3 kHz in 12 of 13 block splits. MAE falls to 5.208 nm (29.9% lower), improving 11 blocks. Removing any one scored block leaves at least 1.749 nm average gain. Squared mean error falls to 22.66 nm² while within-block error is 19.73 nm². Thus 99.4% of this model's MSE reduction concerns the block mean. This percentage is neither explained variance nor a universal physical constant.
- An early average is constant within a block. An additive model cannot use it to create a new trajectory directly. We therefore also considered same-pass predictors, detrended residuals and forests that allow interactions. For primary block holdout, forest ensemble within-block error goes from 20.89 to 27.99 nm² at 5–10 kHz and 21.01 at 1–3 kHz with the early signal. At 1–3 kHz forest MAE improves only from 7.94 to 7.48 nm. Under held rpm, within error does improve in these forest comparisons. The exact percentage above is specific to the nested ridge result.
- Removing linear pass and elapsed effects separately within each block leaves 11.92 nm² observed variance. On held blocks none of the six same-pass residual models improves on zero residual. The 1–3 kHz model yields 12.17 nm² and beats only seven of fourteen shifted controls. This diagnostic uses retrospective centering, not deployable access to test labels.

## What persists across passes

In the exploratory 1–3 kHz analysis, a nearest-centroid rule based on early XYZ vibration assigned 166 of 195 later passes to the correct block among candidates at the same workpiece speed (85.1%, uniform chance 30.8%). Accuracy remained 78.5% for passes 16–20. Matching instead on wheel speed or depth gave 84.6% and 88.7%. Only one primary block pair matches two settings (rpm and depth). These are closed-set comparisons with early examples from each candidate block. Do not equate retrieval with predicting a new condition.

A stronger check held out both the recipient and the donor block. Replacing the recipient's early 1–3 kHz signature with another at the same rpm increased mean roughness error from 4.51 to 7.14 nm, averaging donors per recipient. Eleven of 13 recipients benefited from the correct signal. At 5–10 kHz the corresponding values were 6.89 and 8.12 nm. Donors may differ in other settings. These results rule out the claim that the descriptors convey only nominal workpiece speed.

Early 1–3 kHz level and direction together give 4.69 nm in the fixed-band comparison, versus 6.99 and 7.30 separately. The apparent optimum of three early passes (4.59 nm) is exploratory. One gives 5.35 nm and five give 4.69. No universal minimum number of passes follows. Fixed bands are exposed comparisons, use the nested result for the band-selection procedure.

## Boundaries for interpretation

- **Timing.** Nested band selection gives 6.33 versus 8.14 nm holding out entire rpm levels. Removing elapsed minutes leaves 6.99 versus 7.01 nm on held blocks and 9.42 versus 8.34 nm on held speeds. Using only early cadence and block order in addition to programmed inputs gives 6.36 versus 8.38 nm on held blocks. Cadence can reflect the acquisition protocol. No cooling mechanism is inferred.
- **Chronology.** With only earlier primary blocks for training after six initial blocks, MAE goes from 8.64 to 7.33 nm. Only three of seven future blocks improve, and deleting one can reverse the gain. This is weak support for deployment.
- **Early metrology.** Adding the mean Ra of passes 2–5 to the baseline gives 4.43 nm on held blocks. Also adding the vibration band selected for the vibration-only task gives 4.91 nm. This is not a test of every possible multimodal learner. It gives no reason to replace available early stylus measurements.
- **Assignment and selection.** On all 16 blocks the nested result is 58.91 versus 62.94 nm with a deletion sign reversal. The exploratory fixed 1–3 kHz error rises to 80.32 nm. No broad transfer claim. See EVD-011 for source discrepancies. No significance claim from dependent passes or folds.

## Physical interpretation by scale

The level and orthogonal log-ratios describe the joint response of excitation, transmission and channel gains. A fixed multiplicative gain common to all axes cancels in the ratios. Direction-specific coupling survives. In 5–10 kHz the ratios carry much of the predictive benefit. In 1–3 kHz the joint representation is more useful, with high persistence even at matched rpm. These are different spectral observations. The NGSolve study in EVD-010 covers 5–10 kHz and cannot identify the 1–3 kHz mechanism. The earlier twice-per-turn envelope timing, spectral coupling and EVD-012 grain model remain separate tests of possible explanations. Do not infer a 1–3 kHz natural mode, absolute force or surface-generation mechanism from the predictor. No fresh simulation was needed to answer the information question.

Candidate EVD-013. Proposed fig:p2-block-errors-mssp and fig:p2-persistence. No accepted figure or table changed.
