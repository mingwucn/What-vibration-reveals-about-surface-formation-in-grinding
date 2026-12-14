# What does vibration reveal about surface formation in grinding?

This repository accompanies *What does vibration reveal about surface formation in grinding? Insights from data-driven prediction, contact mechanics and structural dynamics*. It contains the analysis reports, scripts and derived results used to compare forecasts, contact models, structural response and inspection schedules.

## Start here

Run `python -B verify.py` from this directory with Python 3.10 or later. The check reads saved results using the standard library. It needs no raw recordings, GPU or network connection.

For the primary forecast, the expected output is **8.378 → 6.359 nm** for ridge regression when an entire run is withheld. The error decreases in nine of 13 runs. Including the three disputed runs changes the comparison to **50.075 → 76.250 nm**. See [the forecast report](evidence/runs/P2_pass5ml_20261213T081839Z/README.md) for the other learners and controls.

| To investigate | Start with |
|---|---|
| Which files correspond to Supplementary Data 1–19? | [Table index](TABLES.md) and [field guide](DataGuide.md) |
| Which results can I check or rerun? | [Replication instructions](REPLICATION.md) |
| How were records paired? | [Campaign records](evidence/runs/P2_records_20261213T105952Z/README.md) and [alignment sensitivity](evidence/runs/P2_alignment_20261213T145226Z/README.md) |
| Why does the training population matter? | [Common test runs](evidence/runs/P2_generalization_20261213T145226Z/README.md) |
| Does the contact model improve both outcomes? | [Progression controls](evidence/runs/P2_progression_20261214T014026Z/README.md) |
| How much of the spectral difference is an offset? | [Spectral controls](evidence/runs/P2_offset_20261214T014026Z/README.md) |
| Did lower errors improve inspection? | [Inspection schedules](evidence/runs/P2_inspection_20261213T105952Z/README.md) |
| Where are the other reports and scripts? | [Run directory](evidence/runs), [figure recipes](images/nc) and [source identities](SOURCE_BLOBS.txt) |

## Data availability

Raw sensor recordings, intermediate caches, trained checkpoints and profilometer files are excluded because of their size. Research-use access to available large artifacts may be requested from the corresponding author. See [Data availability](DATA_AVAILABILITY.md).

## Reproduction

Follow [REPLICATION.md](REPLICATION.md) for environment setup, input locations and expected results. Historical reports preserve the original commands and filenames. Some reference the original manuscript checkout, server paths or inputs outside this snapshot. Use the root instructions for this release.
