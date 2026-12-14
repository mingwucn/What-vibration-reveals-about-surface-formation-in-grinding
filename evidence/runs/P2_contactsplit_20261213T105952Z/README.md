# TASK-003 · H3 contact histories

Relaxing either constraint failed to improve both outcomes in either primary split. With the shared stock rule, Ra stayed unchanged and vibration moved in opposite directions across splits. Independent selection reproduced the shared rule's held errors on every primary block. All three contact selections had higher primary MAEs than progression for both outcomes.

Equal-block MAEs are pairs of Ra in nm (archived µm × 1000) and V in natural log vector RMS units. Wins count blocks improving both outcomes against progression for independent selection.

| Scope and holdout | Progression | Joint | Shared stock | Independent | Wins |
|---|---|---|---|---|---|
| Primary block | 7.696, 0.287866 | 8.738, 0.365602 | 8.738, 0.365673 | 8.738, 0.365673 | 4/13 |
| Primary rpm | 8.507, 0.388951 | 9.403, 0.416632 | 9.403, 0.416604 | 9.403, 0.416604 | 3/13 |
| All block | 63.038, 0.289195 | 47.594, 0.350311 | 47.589, 0.350311 | 47.700, 0.350094 | 6/16 |
| All rpm | 57.001, 0.410689 | 46.798, 0.407218 | 46.793, 0.407218 | 46.793, 0.407218 | 4/16 |

## Sensitivity

Gain is reference minus candidate MAE. From joint to shared, primary V gains were −0.00007016 by block and +0.00002830 by rpm. Omitting block 10 from scoring reversed the rpm gain to −0.00003671. The corresponding all-scope Ra gains of +0.00497 and +0.00530 nm also reversed on removing block 10. Only all-scope block holdout selected different stock modes (8/16 folds). Moving from shared to independent there cost 0.11127 nm and gained 0.000217 V. No relaxation improved both outcomes together on any one block. Against progression the all-scope rpm averages improved on both outcomes, but omitting any of blocks 7, 10, 12, 13, 15 or 16 reversed the V gain.

## Reproduction and checks

Copy `contact.py` to an empty temporary directory and run `python3 -Bu contact.py /path/to/manuscript` there with NumPy and assertions enabled. Outputs are created beside the script. The manifest identifies EVD-012 inputs. Its producer code served only as specification. No fitting, simulation or new predictions were used.

- Unique pass keys align saved operators and observations, excluding unpaired 1-01. Primary (`core`) excludes 7–9, leaving 259 pairs in 13 blocks. All includes 319 in 16. Each scope holds out whole blocks and separately four rpm groups.
- Nine FE cases combine retained, reset or 2% depth advance (modes 0–2) with zero threshold and removed area, or 0.2 µm and removed or removed-plus-recovered area. At positive threshold the two excitation variants have identical Ra inputs. Threshold changes can already change the profile under the same mode.
- `training_losses.csv` records 333 fold-candidate rows. For each outcome divide mean absolute centered residual by mean absolute centered observation on training passes using archived means and slopes. Means and the two-loss average matched within 1e-9 absolute. Zero slopes occurred 177 times for Ra and 257 for V. Tie counts exclude self.
- `choices.csv` minimizes the two-loss average over 9 identical, 27 same-mode or 81 unrestricted ordered pairs per fold. First exact minimum wins in archive order, Ra outermost. All archived selection flags matched. Other optima within 1e-10 occurred in 6, 13 and 20 of 37 folds respectively. All such alternatives were exact ties.
- Choices were fixed before reading held errors. `block_mae.csv` uses saved MAEs directly. Joint errors matched chosen cases and aggregate scores for all nine cases and three baselines matched the archived summaries within 1e-9. `contrasts.csv` compares all method pairs with equal block weights, first in full (blank omitted field), then excluding each scoring block without reselection. Ties use absolute 1e-10 in reported units. Reversal means a strict sign change beyond that tolerance.

These retrospective omission checks describe sensitivity. Ties and zero slopes limit identification, and even an independent-selection gain cannot establish separate physical causes.
