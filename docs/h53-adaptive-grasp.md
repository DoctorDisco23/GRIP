# H5.3 adaptive grasp: simulation-only commissioning

CMD-compatible launch commands (no installation required):

```bat
cd /d C:\Engineering\01_Active_Projects\GRIP
.venv\Scripts\python.exe -B -m grip.teleop --grasp-mode position
.venv\Scripts\python.exe -B -m grip.teleop --grasp-mode adaptive
```

The existing TEMP Hand Landmarker asset is the default. All 1-5 calibration,
Space arm/re-arm/pause, R and Q behaviours remain. **A toggles position/adaptive**
under the physics lock without jumping applied references. The panel below the
intent history shows mode, controller state, measured/target normal forces,
correction, saturation, intervention and warnings. H5.1/H5.2 force/reserve displays
remain. `--csv h53-trial-01.csv` records these signals; existing files are refused.

## Commissioning and control law

Before selecting gains, settled target changes around 0.027 m were measured:

| Symmetric target m | Left / right normal N |
|---|---|
| 0.0268 | 6.62059 / 6.62059 |
| 0.0270 | 6.81571 / 6.81572 |
| 0.0272 | 7.01085 / 7.01089 |

Local target-to-normal-load slope was **975.64 / 975.74 N/m**. This is an empirical
servo/contact response, not pad material stiffness; it can change with contact
geometry. Reproduce with `python -B -m grip.adaptive_demo --characterize` (also
runs the paired trials). No XML, timestep, inner gain or force limit was changed.

The outer loop uses only H5.1 contacts, H5.2 estimates, applied jaw references
and valid human intent. **No runtime object mass, pose, velocity or true slip
label enters the controller.** Native contact forces and actual friction are
idealized simulated sensing inputs; friction is not identified from real sensors.

For each pad, equivalent required normal load is
`R = sum_i hypot(Ti1/mui1, Ti2/mui2)`, preserving per-contact anisotropy and avoiding
vector cancellation. A pad's current effective coefficient is `sum|Ti| / R`.
When unloaded, use the minimum contact coefficient; retain a nonzero force floor.
The tangential-load envelope is `L=max(current sum|T|, previous L*exp(-dt/2s))`.
This short memory avoids interpreting saturated/declining transmitted friction as
a disappearance of the external load. Request the larger pad's `1.6*L/mu_eff`,
or the current floor. Coefficients below 0.01 are bounded for arithmetic and
explicitly warned; the controller cannot infer untransmitted load from zero force.

After qualifying bilateral contact, use a first-order filtered force and
`delta_q = Ki*(F_target - min(filtered N_left, filtered N_right))*dt` outside the
deadband. Symmetric jaw increments are applied through the existing position
servos. The actual applied reference, not an unapplied accumulating integral,
seeds every increment: saturation does not wind up a hidden position demand.

| Setting | Default | Rationale |
|---|---:|---|
| period_s / filter_hz | 0.020 s / 5 Hz | 50 Hz outer loop, 100 Hz sensing, 500 Hz unchanged physics |
| gain_m_N_s | 0.004 m/(N s) | With measured slope, local time constant ~0.26 s; slower than the contact/servo response |
| deadband_N | 0.10 N | Limits small force chasing; actual force need not equal the requested floor exactly |
| retention_floor_N / acquisition_floor_N | 2.2 / 2.5 N per pad | Nonzero unloaded retention; above H5.2's 2 N stable-entry loading; acquisition floor lasts 0.30 s |
| safety_factor | 1.6 | Nominal ~37.5% sliding reserve, compatible with H5.2 recovery hysteresis |
| max_normal_N / headroom_N | 8 / 0.25 N per pad | Explicit commissioning limit; headroom for sampling/dynamics, not a material-damage rating |
| correction_m / correction_rate_m_s | +/-0.014 m / 0.012 m/s | Covers reduction from maximum pinch toward low-force contact; bounded speed below the original 0.020 m/s manual slew |
| contact_min_N / acquire_s | 0.25 N per pad / 0.12 s | Qualify real bilateral loading before autonomous force increase |
| intervention_N / intervention_s | 1 N / 0.60 s | Finite boost for H5.2 friction-risk MARGINAL or SUSPECTED_SLIP; no indefinite escalation |

All ForceSettings values are configurable, e.g. `--force-setting max_normal_N=6`.
The default working target caps at 7.75 N. A local-slope guard also caps predicted
inward increments using unfiltered 100 Hz normal loads. It can unload excessive
pressure before force acquisition qualifies, but never adds blind unilateral
compression. Once acquired, one-sided/invalid contact freezes autonomous inward
action; LOST requires release/regrasp. A 0.50 s quiet STABLE interval can re-arm
the intervention; persistent risk alone cannot repeatedly increase its duration.

The correction envelope, stroke and rates bound references. If an inherited
reference lies outside the envelope, it cannot move farther outside it. A force
versus correction conflict is warned rather than silently exceeding correction
limits. **This feedback guard is not a mathematically hard physical force cap**:
impacts, altered contact geometry and pre-existing overload can exceed it and are
reported. Human release and tracking HOLD have higher priority than regulation.

Raw opening intent <=0.018 m cancels adaptation at the next 2 ms step and opens
through the existing bounded manual reference slew, without waiting for force or
pinch filters. Other pinch changes during regulation are not direct force requests.
HOLD freezes the last applied references exactly, even if force is excessive;
the warning explains why no autonomous unloading occurs. Mode changes/re-arming
discard force-loop state, seed applied references and requalify acquisition.
Position mode remains the original unconstrained-by-outer-force-loop baseline.

## Matched demonstrations and actual results

```bat
.venv\Scripts\python.exe -B -m grip.adaptive_demo
.venv\Scripts\python.exe -B -m pytest -q -p no:cacheprovider tests/test_adaptive.py
```

Each paired trial uses the same initial physical state and scripted position
requests: acquisition, lift at 4 s, 90-degree roll at 7 s, tracking HOLD from
8.8-9.4 s, measured-state re-arm, disturbance at 11.5 s and release at 14.5 s.
Only the selected outer-loop mode differs. Friction disturbances change the
object geom in memory identically in both runs; model files remain untouched.
The excessive-compression pair starts in position mode at 0.034 m; adaptation
is explicitly enabled at 3 s in its adaptive run.

Evaluation-only object COM motion relative to the wrist defines downward slip
(>2 mm/s for 30 ms). Recovery is the beginning of a subsequent <0.5 mm/s interval
lasting 200 ms while geometry remains retained. Geometry extents independently
detect full separation. None of this truth is passed to the controller.

| Trial | Position result | Adaptive result |
|---|---|---|
| mu 0.6 -> 0.31, 8 N limit | Retains; mean 6.816 N/pad, peak 6.816 N; no measurable downward slip | Retains; mean 2.837 N/pad, peak 4.665 N; 0.209 mm slip recovered in **40 ms** |
| Abrupt mu 0.6 -> 0.25, 8 N limit | Retains at ~6.816 N/pad | **Drops**; peak 4.151 N, ~92.2 mm relative drop; alternating unilateral contacts inhibit corrective closing |
| Excess initial compression | Retains ~13.666 N/pad | Retains; mean 2.789 N/pad, settled ~2.283 N; inherited peak 13.666 N |
| mu 0.6 -> 0.15, 4 N limit | Retains at ~6.816 N/pad, violating the comparison force limit | **Drops with warning**, peak 3.806 N; zero over-limit samples. Evaluation-only static requirement is 4.905 N/pad, so retention is physically infeasible under this cap |

Means use 6.5-14.5 s, except excess uses 3-14.5 s to include unloading. Means in
failed trials include zero contact after the drop and must not be treated as force
efficiency successes. Settled pre-disturbance adaptive force was 2.111 N versus
6.816 N baseline (about 69% lower); target-floor RMSE was 0.0886 N versus 4.616 N.
Adaptive force tracking RMSE over regulating samples was 0.325 N in the recovery
trial and 1.542 N in the excess trial, which includes unloading the initial force.

Steady 6.5-7 s force peak-to-peak was <=1.3e-5 N in these deterministic ideal
simulations; the late retained recovery window was <=4.9e-8 N. These tiny values
do not predict real sensor noise. Recovery saturation lasted 0 s; the finite
intervention lasted 0.60 s. Abrupt-drop saturation lasted 0.04 s, excess unloading
0.60 s, and infeasible saturation 0.12 s. Those are rate/correction/target-limit
flags, not a claim that measured force reached its cap.
The infeasible trial applied its boost for only 0.04 s before valid bilateral
regulation became unavailable; a frozen intervention episode is not displayed
as an applied boost.

No adaptive force-limit violations occurred in recovery, abrupt-drop or infeasible
trials. In the excess trial there were **49 post-enable 100 Hz samples (0.49 s)
above 8 N**, inherited from position mode; total over-limit samples including
pre-enable were 157 versus baseline 1258. The force cap cannot remove an existing
load instantaneously. All HOLD reference changes and mode-switch reference jumps
were exactly zero. Jaw targets stayed within 0-0.034 m, both modes released to the
table, and no MuJoCo warnings occurred.

The first strong-drop attempt failed; it remains the abrupt case rather than
being hidden by gain escalation. The successful mild slip is short enough that
force/friction feedback acts before H5.2's 80 ms suspected-slip confirmation;
MARGINAL evidence supplies a bounded reserve boost. Baseline has more retention
robustness in these disturbances because it spends more force. Thresholds/gains
are commissioning defaults, not optimized or statistically validated settings.

The final focused suite passed 21 tests, including the directly affected contact/
CSV check. CLI and in-memory overlay checks passed. Live adaptive webcam operation
still requires manual acceptance.

For manual acceptance: calibrate, hold the hand low, close on the object, wait for
REGULATING, then lift/roll and compare A modes. Try excess closure in position
mode before enabling adaptive mode; watch load decrease without qpos jumps.
Test open-hand release and tracking loss. Existing pinch noise, occlusion and
cross-axis coupling remain. Scalar force budgeting is not full wrench closure;
contact loss, rapid disturbances, friction uncertainty and strict unilateral
inhibition can defeat recovery. No mass oracle, artificial object forces,
attachments, hardware, ROS, new dependency, commit or push is introduced.
