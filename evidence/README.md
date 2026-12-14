# Retained evidence

[Start here for journal-neutral figure data and MyVis composition notes](neutral/README.md).
Store source manifests, verified extracts, original numerical outputs and audit
records here. Preserve originals. Keep restricted or sensitive data outside Git
and document a controlled locator and access policy instead.

An `EVD-XXX` record identifies a retained repository file by its Git blob SHA.
For external literature, retain an original extraction or verification note with
DOI/URL, access date, exact page/table/section locator and applicability limits;
the hash identifies that note, not the external article's authenticity. Verify
the external source separately. Avoid storing copyrighted full texts without rights.

Record population, units, protocol, uncertainty and campaign/dataset lineage.
Never convert a successful checksum into a finding or an author approval. Do not
silently replace evidence: revise identity and reassess its dependent claims.

Copy each selected computation run intact to `runs/<run-id>/`, including its
manifest, recorded configuration and provenance, and checksummed payloads.
The adjacent `runs.lock.json` pins each manifest SHA-256. The paper's figure
and table recipes use the run IDs to find their inputs. Keep any raw extract
needed by a figure inside its sealed run so the manuscript can rebuild away
from the research master.

## Nature Communications supplementary tables

The [table index](derived/nc/README.md) traces Supplementary Data 1–15 to their registered sources. EVD-030 retains the recording crosswalk. Existing evidence supplies the other fourteen tables. The manuscript builder checks those sources in place.

## Local verification records

[EVD-031](derived/task004-audit/manifest.json) identifies the retained [TASK-004 source index](derived/task004-audit/source_index.csv) and [Job C reference table](derived/task004-audit/C_reference.csv). All 94 source identities and the reference values from EVD-019 and EVD-028 were checked. The tables document the existing assessment. The original [decision and rounding qualification](../research/handoffs/TASK_004_RETURN.md) remain in force.

## P2 findings and retained runs

**Vibration improved prediction in this archived campaign. The measurements do not establish that rotation caused the roughness changes.** These retrospective runs share the P1 campaign. Neither is an independent replication.

- [EVD-002 · exploratory pilot](runs/P2_20261212T222439Z-68e1a25/README.md) includes the source audit, 320 vibration records summarized by turn, timing limitations and the fixed-forest baseline. Its advantage over the training median was sensitive to individual blocks.
- [EVD-003 · full study](runs/P2_full_20261212T223803Z_r2/README.md) includes paired predictions, signed contributions, sensor removals, simulation controls and measured comparisons. Use this version for the nested analysis. The earlier full export had the same numerical results and denser plot ticks.

### What the comparisons support

Across 319 labelled passes, the multimodal forest reduced equal-block MAE from 0.03398 µm for the training median to 0.02677 µm at seed 42. The advantage persisted across three seeds and single-block deletions from the mean. It won in 9 of 16 individual blocks at seed 42. Removing vibration raised error to 0.07214 µm. Removing AE gave 0.02659 µm. Adding kinematic features gave 0.04341 µm. See [paired results](runs/P2_full_20261212T223803Z_r2/summary.csv).

The strongest model contribution came from Y above 24 kHz, beyond the nominal 10 kHz working range. Among 13 blocks with undisputed settings, median within-block rank correlation between Z vibration at 5–10 kHz and Ra fell from 0.492 to 0.065 after adjustment for archive index. Actual time order remains uncertain. See [sensitivity analysis](runs/P2_full_20261212T223803Z_r2/index_sensitivity.csv).

The original once-per-turn simulation failed the 60 rpm check. The exploratory twice-per-turn model matched the Z band envelope peak within the specified tolerance in 10 of 13 blocks. Three were ambiguous. Relative power near twice nominal speed showed little association with Ra (median rank correlation −0.059). This limits the conclusion to a candidate modulation pattern. See [rival comparisons](runs/P2_full_20261212T223803Z_r2/harmonic_check.csv).

Each sealed run includes its original transfer receipt, checksums, analysis sources and standalone renderer. Run the renderer from its own directory using a separate output directory. The lock pins both manifests. The proposed figures remain candidates pending manuscript review.

[EVD-004 · XYZ polar comparison](runs/P2_axes_20261212T225832Z/README.md) compares the three sensor axes at nominal workpiece speed for pass 3-01 and checks setting associations across blocks. The shared angular origin is arbitrary.

[EVD-005 · campaign mechanics](runs/P2_mechanics_20261212T230418Z/README.md) contains the [XYZ atlas](runs/P2_mechanics_20261212T230418Z/atlas.pdf) and [setting, contact and surface comparisons](runs/P2_mechanics_20261212T230418Z/mechanics.pdf). Relative axis amplitudes improved prediction, with substantial sensitivity to archive order. Twice-per-turn modulation tracked peak frequency. Its physical source and causal relationship to finish remain unresolved.

[EVD-006 · pass sequence and rotation](runs/P2_history_20261212T233438Z/README.md) checks TDMS order, early-to-late changes, speed interactions and half-turn asymmetry. See [two-page comparison](runs/P2_history_20261212T233438Z/history.pdf).

[EVD-007 · multiscale simulation](runs/P2_state_20261212T235052Z/README.md) compares progression, contact and grain scenarios. See [two-page comparison](runs/P2_state_20261212T235052Z/simulation.pdf).

[EVD-008 · transient dynamics and XYZ phase](runs/P2_dynamic_20261213T001213Z/README.md) compares held predictions and simultaneous channel estimates. See [two-page comparison](runs/P2_dynamic_20261213T001213Z/dynamic.pdf).

[EVD-009 · carrier simulations](runs/P2_carrier_20261213T002233Z/README.md) compares modulation and carrier coherence. See [two-page comparison](runs/P2_carrier_20261213T002233Z/carrier.pdf).

[EVD-010 · frequency substructuring](runs/P2_closure_20261213T003217Z/README.md) compares coherence and held roughness. See [two-page comparison](runs/P2_closure_20261213T003217Z/closure.pdf).

[EVD-011 · source linkage](runs/P2_source_20261213T004257Z/README.md) compares workbook and thesis settings. See [two-page comparison](runs/P2_source_20261213T004257Z/source.pdf).

[EVD-012 · shared engagement](runs/P2_bridge_20261213T005500Z/README.md) compares roughness and vibration. See [two-page comparison](runs/P2_bridge_20261213T005500Z/bridge.pdf).

[EVD-013 · operating block discrimination](runs/P2_mssp_20261213T010500Z/README.md) compares block and pass information. See [two-page comparison](runs/P2_mssp_20261213T010500Z/mssp.pdf).

[EVD-014 · lower band](runs/P2_lowband_20261213T012500Z/README.md) tests speed scaling and local peak suppression. See [spectral comparison](runs/P2_lowband_20261213T012500Z/lowband.pdf).
