# Where the 19 supplementary tables come from

The numbers in Supplementary Note 12 are export names. The [research registry](../../../research/registry/evidence.json) identifies their sources. The [machine-readable index](supplementary.json) pins the exact files by Git blob and SHA-256. [DataGuide.md](../../../main/nc/DataGuide.md) explains fields, units and limitations.

| Supplementary Data | Evidence | Retained file |
|---|---|---|
| 1 | EVD-025 | [linkage.csv](../../runs/P2_records_20261213T105952Z/linkage.csv) |
| 2 | EVD-012 | [fits.csv](../../runs/P2_bridge_20261213T005500Z/fits.csv) |
| 3 | EVD-023 | [training_losses.csv](../../runs/P2_contactsplit_20261213T105952Z/training_losses.csv) |
| 4 | EVD-030 | [recording_crosswalk.csv](../../derived/nc/recording_crosswalk.csv) |
| 5 | EVD-018 | [selection.csv](../../runs/P2_pass5ml_20261213T081839Z/selection.csv) |
| 6 | EVD-018 | [by_block.csv](../../runs/P2_pass5ml_20261213T081839Z/by_block.csv) |
| 7 | EVD-018 | [summary.csv](../../runs/P2_pass5ml_20261213T081839Z/summary.csv) |
| 8 | EVD-026 | [alignment_bounds.csv](../../runs/P2_alignment_20261213T145226Z/alignment_bounds.csv) |
| 9 | EVD-027 | [cohort_decomposition.csv](../../runs/P2_generalization_20261213T145226Z/cohort_decomposition.csv) |
| 10 | EVD-027 | [common_run_comparison.csv](../../runs/P2_generalization_20261213T145226Z/common_run_comparison.csv) |
| 11 | EVD-028 | [spectral_alignment.csv](../../runs/P2_structuralpattern_20261213T145226Z/spectral_alignment.csv) |
| 12 | EVD-029 | [physical_alignment.csv](../../runs/P2_contactpattern_20261213T145226Z/physical_alignment.csv) |
| 13 | EVD-024 | [inspection_runs.csv](../../runs/P2_inspection_20261213T105952Z/inspection_runs.csv) |
| 14 | EVD-015 | [polar.csv](../../neutral/polar.csv) |
| 15 | EVD-015 | [angular_controls.csv](../../neutral/angular_controls.csv) |
| 16 | EVD-032 | [run_scores.csv](../../runs/P2_progression_20261214T014026Z/run_scores.csv) |
| 17 | EVD-032 | [summary.csv](../../runs/P2_progression_20261214T014026Z/summary.csv) |
| 18 | EVD-033 | [components.csv](../../runs/P2_offset_20261214T014026Z/components.csv) |
| 19 | EVD-033 | [summary.csv](../../runs/P2_offset_20261214T014026Z/summary.csv) |

## Recording crosswalk

Supplementary Data 4 is the one derived table first registered from the edition 08 review folder. Its three inputs are [linkage.csv](../../runs/P2_records_20261213T105952Z/linkage.csv) from EVD-025, [passes.csv](../../runs/P2_mechanics_20261212T230418Z/passes.csv) from EVD-005 and [clock.csv](../../runs/P2_history_20261212T233438Z/clock.csv) from EVD-006. The archived recipe at revision `765a7c97e148514049eeb6e811ad46766405130f` joined the tables on `pass_key`. The regression test replays this join in a temporary directory and compares all 320 rows byte for byte.

The table retains 319 archived means, including five contradictory assignments and 314 uncertain assignments. The recording clock applies to the accelerometer. The join adds no independent evidence of stylus timing or specimen identity. The flags identify 260 primary signals, 259 paired observations and 195 later targets. Keep all historical exclusions and the qualification for EVD-028.

## Review copies

Ordinary builds verify the originals in place. Run `python -B compile.py --supplementary-data` to include a single internal ZIP with the 19 named CSVs and the guide. Data release remains subject to author confirmation.

For the local edition 08 migration, the original SupplementaryData4.csv moved to the registered recording crosswalk above. The other fourteen copies and the original checksum list moved to `evidence/exports/NC-Review-08/` on the author's workstation. Those historical copies are excluded from Git and never serve as build inputs. The subsequent [output consolidation](../../../research/writing/nature/output-history.md) preserved the PDFs, guides, receipts and earlier editions in a single local recovery archive. The current build refreshes only the verified deliverables.
