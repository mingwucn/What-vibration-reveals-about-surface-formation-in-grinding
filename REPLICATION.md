# Reproducing the comparisons

## 1. Check the saved results

From the checkout root, run the following in a terminal. Python 3.10 or later is sufficient. The optional virtual environment keeps this check separate from any modelling software.

```sh
python -m venv .venv
# Linux or macOS
. .venv/bin/activate
# On Windows PowerShell use .\.venv\Scripts\Activate.ps1 instead
python -B verify.py
```

The script reads [SHA256SUMS](SHA256SUMS) and the 19 [indexed tables](TABLES.md). It exits with an error for a changed file or failed comparison. The SHA-256 and Git blob identifiers describe the original files. The source revision in [SOURCE_BLOBS.txt](SOURCE_BLOBS.txt) belongs to the manuscript repository. Run-specific manifests and indexes may identify earlier revisions.

| Calculation | Saved inputs | Expected check |
|---|---|---|
| Forecast errors | [81,000 predictions](evidence/runs/P2_pass5ml_20261213T081839Z/predictions.csv), Data 6–7 | Average absolute error over positions 6–20 per run, then average runs equally. Verify 432 MAE comparisons to numerical tolerance. |
| Inspection | Data 13 | For the seven later runs at the training 90th percentile, uniform and both ridge schedules check positions 8, 13 and 18. Each misses three of three high passes in 21 checks. |
| Contact | Data 16–17 | Check reference and candidate run averages in 64 comparisons for roughness and log vibration. Units depend on the metric. |
| Spectra | Data 18–19 | Check 168 equal-run summaries of MAE, MSE and magnitude and pattern components before and after centring. |

Read the printed arrows as reference → selected vibration band with the early clock. The **core** set omits runs 7–9 because their correspondence is disputed. **All** includes them. A **block** holds out one run and **rpm** holds out an entire workpiece speed. The primary ridge results are 8.378 → 6.359 nm across 195 targets under run holdout and 8.870 → 6.760 nm under speed holdout. For the forest use the ensemble of seeds 42–44.

These checks reproduce arithmetic conditional on the saved inputs. They cannot verify pairing, regenerate measurements or confirm the historical fits.

## 2. Optional pass-5 model rerun from derived inputs

The [recorded environment](evidence/runs/P2_pass5ml_20261213T081839Z/manifest.json) used Linux x86-64 and Python 3.11.11. The following Bash commands use a separate directory because the producer writes next to its scripts. It launches ten worker processes. The package list applies to this benchmark only.

```bash
set -eu
root="$PWD"
run="$root/evidence/runs/P2_pass5ml_20261213T081839Z"
work=$(mktemp -d)
echo "$work"
python3.11 -m venv "$work/venv"
. "$work/venv/bin/activate"
python -m pip install -r "$root/requirements-pass5.txt"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B "$run/audit.py"
cp "$run"/{benchmark,common,audit}.py "$work/"
cd "$work"
python -B benchmark.py "$root"
python -B audit.py
```

The producer reads observed values from the bridge run, recording times from the history run and bands and reference folds from the MSSP run under [evidence/runs](evidence/runs). It checks the archived ridge results before tree fitting. Compare the new `summary.csv` with [Data 7](evidence/runs/P2_pass5ml_20261213T081839Z/summary.csv) by scope, split, clock, learner, seed, design, control and metric. Keep new outputs separate and record package versions and any differences. This recipe is based on the retained run record. Only the saved-output check in section 1 was executed for this release.

## 3. Historical records and external inputs

The [NC inventory](evidence/runs/P2_logonc_20261213T155241Z/README.md) describes the paper's forecasts and physical comparisons. Several original scripts check specific Git commits and handoff files. This snapshot lacks that private history. Request the matching environment and inputs before attempting those workflows. Original per-run checksum files may list excluded arrays. Use the root checksum list for this snapshot. Figure recipes also refer to manuscript sources and MyVis revision `17c9a7e1a0ca126a2c3f92d0eaebc3d52561a880`.

The earlier [Fusion inventory](evidence/runs/P2_logofusion_20261213T155241Z/README.md) assesses completed passes under grouped validation. Its historical canonical predictions and later reruns must be identified by their own source records. Neither is a pass-5 forecast. The [archived loader](evidence/runs/P2_logofusion_20261213T155241Z/artifacts/270476cf/src/grinding_physic_fusion/data/dataset.py) resolves paths relative to the Fusion working directory. For that workflow only, place supplied inputs in a separate working copy under `data/AE/`, `data/Vibration/`, `data/parameters.xlsx`, `data/surface roughness.csv` and `data/intermediate/` as applicable. Request the matching source environment with the files. See [access instructions](DATA_AVAILABILITY.md).
