# Transient mechanics and simultaneous channel tests

[Polar maps and held comparisons](dynamic.pdf) · [Design](design.md)

## Result

At 60 and 80 rpm, the imposed second order is 2 and 2.67 Hz. The lowest uncoupled frequency in the reference reduced system is 234 Hz. Hence the slow response is nearly static in this scenario. Finest dynamic and static relative force amplitudes differ by at most 0.00000209. No contact opens in the nominal mixed case. Higher-frequency excitation or structural modes outside this reduced basis remain possible. This tests slow modulation of a 5–10 kHz vibration envelope. It cannot resolve the high-frequency carrier.

Predicting measured relative amplitude by proportional tool-force transfer fails. The dynamic held-block MAE is 0.309239 versus 0.309238 static, 0.155538 settings and 0.122053 training mean. Held-speed MAEs are 0.264702, 0.264704, 0.148730 and 0.151564 respectively. Six core blocks and two speeds cannot identify the machine. Sensitivity including 7 and 9 retains the negative conclusion. The assumed fixed runout is common to all settings.

In the 120 primary passes the circular mean 2× phase differences X minus Y and Z minus Y are −1.31° and −5.73° with resultant lengths 0.996 and 0.980. These are harmonic phases, not shaft angles or delays. Simultaneous Y estimates complex X and Z harmonics with relative vector errors 0.110 and 0.259 across held blocks, 0.121 and 0.279 across held speeds. In the block test the best wrong pass offsets give 1.286 and 1.274. This exploratory control supports shared timing. Common sensor pickup, structural transmission and shared excitation remain alternatives. No independent shaft, force, roller mass, damping or wheel topography calibration was identified in the checked settings and named recording channels. AI3 and AI7 lack physical labels. Do not infer a defect position or a causal driver.

## Numerical details

mass.py extends the EVD-007 projected elastic solve. SI time in s, length mm, force N, mass N s²/mm. basis1 and basis2 store 9×9 elastic compliance C, projected mass M in unit-load coordinates, scalar translation mass m. Free elastic coordinates solve C V = M V Λ. B maps mass-normalized coordinates to tool and roller displacements with translations and independent roller springs appended. Modal equations q'' + 2ζωq' + ω²q = BᵀF use unilateral F = 100000 max(g−Bq,0)^1.5 in N, g in mm. Positive closure. Two-stage L-stable diagonally implicit Runge–Kutta, gamma 1−1/√2, Newton with line search. Mixed shape prescribed as cos(u)+2 cos(2u) µm at port angle minus rotation u. Independent meshes preserve EVD-007 compliance. This is a reduced model with fixed basis, no measured modal calibration or guarantee of high-frequency convergence.

transients.npz keys in response.csv contain float64 forces [3n samples, depths 20/30/40/50 µm, 9 contacts] at steps 1 through 3n. Tool first then rollers at +103,+118,+144,+160,−103,−118,−144,−160 degrees. Use last revolution, twice DFT magnitude divided by DC. Static reference uses 64 samples. Round control and initial equilibrium passed. Mesh change at 512 below 1.1e−9. Time refinement extended because the inertial difference was small. fine CSVs store summaries at 2048 and 4096 steps per turn. Finest change below 5.1e−7. Use 4096 for prediction. Drift compares last two turns. Residual in N. Sensitivity cases remain at 512.

## Measurement and display

Reuse EVD-005 central eight seconds and nominal turns. Blocks 3,4,6,10,13,16 primary, plus 7 and 9 for sensitivity. Block 8 and slower blocks lack six turns. Average turns per pass in each of 32 bins, normalize by channel mean. Verify 2× amplitude against archived passes. phase.csv gives relative radians, phase_summary.csv circular summaries. polar.csv averages 20 aligned passes per block, sample columns 0–31 in 11.25° increments. Rotate each spectrum by minus half Y second-order phase times harmonic number. Suppress odd orders and Nyquist to avoid half-turn ambiguity. Symmetry is imposed only for display. Tests use unaligned complex harmonics.

held.csv gives block predictions, scores.csv and deletions.csv retain equal-weight errors and deletion sensitivity without refitting. Training standardization uses population SD, constant settings centered with divisor one. Each axis uses its own intercept-free proportional gain for forces. cross_held.csv stores real and imaginary parts of measured and estimated second harmonics. cross.csv retains all shifts and cross_summary.csv the best mismatched control. Complex gain is sum of conjugate Y times target divided by summed squared Y magnitude on training passes. No random draws. Tables use integer IDs, text categories and double precision measures. No inferential intervals.

## Reproduction

Offline run python -B render.py OUTPUT in extraction with NumPy, pandas and Matplotlib. The renderer reads frozen tables only. Proposed labels fig:p2-relative-polar and fig:p2-transient-tests. No accepted figure changes.

For numerical replay copy Python sources into a fresh directory. R and M below denote pinned EVD-007 and EVD-005 run directories in the manuscript. Set BLAS and OMP threads to one. Run mass.py R with NGSolve and netgen-mesher 6.2.2608, netgen-occt 7.8.1, ngsolve-openblas 0.3.33, NumPy 2.4.6 and SciPy 1.17.1. Use base Python per receipt for dynamics.py R, then refine.py R N RPM for N in 2048,4096 and RPM in 60,80, then eval.py M and cross.py M. Optional check.py MANUSCRIPT from server root verifies parent pins and lists recorded channels and workbook headers. Raw data are unnecessary for numerical replay. Calibration follows only from new independent measurements.
