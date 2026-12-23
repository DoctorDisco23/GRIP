# H5.2: observational grasp stability and slip evidence

```powershell
Set-Location C:\Engineering\01_Active_Projects\GRIP
.\.venv\Scripts\python.exe -B -m grip.teleop --model "$env:TEMP\grip-handtracking\hand_landmarker.task"
```

Existing 1-5 calibration, Space arm/pause/re-arm, R reset and Q quit are unchanged.
The H5.2 panel adds state, worst loaded-point friction reserve and the latest
transition with simulation timestamp. Red means SUSPECTED_SLIP or LOST. Existing
force/history displays remain. `--csv .\h52-trial-01.csv` adds estimator evidence,
event IDs and a bounded recent-event JSON list; rows still follow the existing
camera logging cadence. The last 20 transitions survive short camera logging gaps.

## State semantics

All durations use the H5.1 **simulation solve timestamp**, at 100 Hz normally.
The estimator reads forces and command metadata only; it never changes controls,
geometry, physics, conditioning or tracking-loss HOLD.

| State | Meaning |
|---|---|
| FREE | No persistent force-bearing pad contact and no outstanding grasp-loss history |
| UNILATERAL | One pad has persistent loading |
| BILATERAL | Both pads acquired contact; further stability evidence is pending, or motion lacks corroborating risk |
| STABLE | Persistently loaded bilateral contact, friction reserve and quiet relative contact motion; **not proof of force closure or retention** |
| MARGINAL | Weak normal loading, little/undefined friction reserve, or a pending contact interruption |
| SUSPECTED_SLIP | Established bilateral history plus persistent relative tangential motion **and** friction/load risk, without explicit release evidence |
| LOST | Established bilateral contact has disappeared on one/both sides persistently, without release evidence; loss of grasp contact, not proof the object has hit the floor |

Bilateral history is established after 80 ms. Acquisition first passes through
BILATERAL; STABLE needs a further 300 ms qualifying candidate. State changes
otherwise need 60 ms contact or 80 ms marginal persistence. Once emitted, a slip
warning requires 300 ms recovery evidence to clear. LOST latches until contact
reacquisition or a subsequent open-command acknowledgement; it is not silently
converted to FREE. Threshold crossings have separate on/off values.

## Evidence, initial thresholds and configuration

Pinch normal loads are summed independently. Only points with N >=0.02 N
contribute friction/motion evidence, avoiding unstable near-zero ratios.
`U=max(per-point utilization)` and worst-point reserve fraction is `1-U`, without
clipping negative values. Scalar reserve in N sums `min(mu1,mu2)*N - |T|` over
those loaded points: exact for the current isotropic contact friction and a
conservative tangent budget for anisotropy, not a full 6D grasp-wrench margin.
Motion is the larger pad's normal-weighted mean of contact-point **speed
magnitudes**, so opposing rotational velocities cannot cancel.

| Parameters (GraspSettings names) | Defaults | Basis/role |
|---|---|---|
| contact_on_N / contact_off_N | 0.10 / 0.05 N | Exclude tiny native numerical contacts, with Schmitt hysteresis |
| point_min_N | 0.02 N | Ignore lightly loaded point utilization spikes |
| stable_on_N / weak_on_N | 2.0 / 1.5 N per pad | Current 0.15 kg, mu=0.6 vertical-grasp minimum is 1.226 N per pad; provisional margins, not orientation-independent sufficiency |
| usage_on / usage_off | 0.80 / 0.65 | Enter/leave friction risk with 20%/35% reserve fractions |
| slip_speed_on_m_s / slip_speed_off_m_s | 0.002 / 0.0005 m/s | Well above H5.1 quiet hold speeds near 4e-7 m/s; provisional, not calibrated tactile thresholds |
| slip_persist_s / slip_evidence_gap_s | 0.08 / 0.03 s | Accumulate corroborated intervals; bridge at most three 100 Hz dropout periods, without counting gaps as evidence |
| loss_persist_s / recover_s | 0.12 / 0.30 s | Confirm loss and avoid instant warning clearance |
| stable_persist_s / contact_persist_s / marginal_persist_s / acquire_s | 0.30 / 0.06 / 0.08 / 0.08 s | Qualification/acquisition persistence |
| history_s / load_drop_fraction | 0.50 s / 0.30 | Detect >=30% normal-load decline relative to the recent peak |
| release_jaw_m / release_memory_s | 0.018 m / 0.50 s | Recognize a command crossing into clearly open intent; short memory across interruption |
| rotation_rate_rad_s / rotation_memory_s | 0.10 rad/s / 0.20 s | Informational rotation flag, never an unconditional slip veto |
| max_gap_s | 0.10 s | Invalidate an estimate and reset temporal evidence on measurement gaps |

For example, override any numeric setting without adding a config file:

```powershell
.\.venv\Scripts\python.exe -B -m grip.teleop --grasp-threshold slip_speed_on_m_s=0.003 --grasp-threshold slip_persist_s=0.10
```

Usage alone produces risk, not a slip alarm. Motion alone removes quiet stability
qualification, not an automatic slip alarm. Motion combined with low loading,
high usage or recent load decline must accumulate 80 ms of corroborated intervals.
Short native contact gaps initially caused a missed slip with strict consecutive
persistence; bounded gap bridging fixes that demonstrated failure. Longer gaps
reset accumulation. Intentional rotation is not masked: low-risk coherent contact
motion remains unalarmed, while actual friction-limited rotation can still warn.

Release evidence uses the valid **raw operator command**, separately from the
conditioned actuator target, so filtering lag does not mislabel an obvious open
gesture as unexpected loss. An open request must cross from above 0.018 m to at
or below it after acquiring a grasp; merely holding a constant low command is
not treated as release. Partial pressure reduction above that threshold is not
assumed intentional release. This is command-consistent inferred intent, not
knowledge of the user's purpose. Sensor evidence continues through tracking HOLD;
HOLD is not an open request. Release-related motion is still measurable, but it
does not generate an unexpected-slip/loss alarm.

## Reproducible demonstration and limits

```powershell
.\.venv\Scripts\python.exe -B -m grip.stability_demo
.\.venv\Scripts\python.exe -B -m pytest -q -p no:cacheprovider tests/test_stability.py
```

Two native-physics trials use the unchanged object, friction and position servos.
The unloading trial includes free motion, actual one-jaw contact, bilateral
acquisition, lifted hold, 90-degree rotation, gradual compression reduction and
a drop. The second trial performs a normal grasp/lift/rotation followed by an
explicit release. No model parameters are adjusted to produce estimator success.

Independent evaluation uses finite differences of object COM position relative
to the wrist: downward speed >2 mm/s sustained 30 ms defines slip onset. Full
separation is independently determined from object/pad world geometry extents,
not the estimator's contact flags. Relative body pose also checks the retained
hold/rotation intervals (<0.5 mm translation change and <1 degree rotation change).
Slip events match only between independent onset and 0.2 s after separation;
loss events match within 0.3 s after separation. Unmatched alarms are false events.

Observed unloading: MARGINAL at 15.098 s; independent slip onset 15.748 s;
SUSPECTED_SLIP 15.868 s (**120 ms latency**); full separation 16.018 s; LOST
16.148 s (**130 ms latency**). All seven states occur. The release trial returns
to FREE with an intentional-release event and no unexpected loss. The final
object COM rests at 0.024983 m in both trials. There were **zero false alarm
events and zero missed target events** in these two development scenarios, and
no MuJoCo warnings. Intentional-release physical sliding is excluded from the
unexpected-slip target class. This is not a held-out/general accuracy estimate.

Manual test: grasp and lift, rotate while watching the estimate, then gradually
relax compression and finally open fully. Also test camera loss while holding:
command HOLD is unchanged and the physical estimate continues. Noisy/occluded
pinch commands can produce real physical force changes; the estimator cannot
repair them or infer genuine human intent. Low loads, impacts, very brief slip,
rocking, contact patch changes and other masses/frictions may require retuning.
The scalar reserve is not force closure. Invalid measurements carry valid=False;
prior state/history is retained but temporal accumulation is cleared. No automatic
force correction, slip recovery, new dependency or autonomous action is added.
