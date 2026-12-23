# H4.2: raw versus conditioned intent

Launch from PowerShell (no installation needed):

```powershell
Set-Location C:\Engineering\01_Active_Projects\GRIP
.\.venv\Scripts\python.exe -B -m grip.webcam_demo --model "$env:TEMP\grip-handtracking\hand_landmarker.task"
```

H4.1 keys and raw mappings are preserved: 1/2 closed/open pinch, 3 neutral roll,
4/5 lower/upper lift, R reset, Space pause/resume/re-arm, Q quit. After completing
calibration, press Space to arm conditioned output. Raw commands remain available
independently. Every accepted calibration capture disarms and resets conditioning;
a rejected capture preserves both calibration and conditioning. The sidebar
shows both validities, re-arm state, settings and rolling processing FPS. Yellow
is raw and green is conditioned, in the bars, roll indicator and five-second
traces. Invalid intervals are gaps, not held-value lines.

## Provisional defaults and semantics

These are **untuned starting values**, not experimentally optimized settings or
guarantees about a physical actuator. Conditioning applies to calibrated command
coordinates, not to landmark positions or the normalized raw pinch ratio.

| Channel | Cutoff Hz | Deadband | Maximum slew | Rationale |
|---|---:|---:|---:|---|
| Pinch: each symmetric jaw | 3 | 0.0003 m | 0.020 m/s | Moderate smoothing; a full 34 mm command stroke takes at least 1.7 s |
| Lift | 2 | 0.001 m | 0.050 m/s | Slower height channel; 130 mm takes at least 2.6 s |
| Roll | 2 | 0.0174533 rad (1 degree) | 0.8 rad/s | About 46 degrees/s, near the average speed of the validated 90-degree/2 s wrist profile |

For consecutive valid timestamps, `dt = t - t_previous` and
`alpha = 1-exp(-2*pi*cutoff_hz*dt)`; use `filtered += alpha*(target-filtered)`.
Cutoffs are independently configurable and must be positive. Time constants are
approximately 53 ms at 3 Hz and 80 ms at 2 Hz; total perceived lag also includes
the slew limit, camera, inference and rendering.

The deadband compares the low-pass value to the **previous conditioned output**.
At error magnitude <= the configured width, hold that output. Outside the band,
use the full error, without subtracting the band width. The low-pass state keeps
evolving, so a sustained change can eventually cross the deadband. Zero disables
the deadband. Slew limiting then clips each output increment to +/- `rate*dt`.
This is a velocity limit on intent commands, not an acceleration or torque limit.
Final bounds are jaw [0, 0.034] m, lift [0, 0.130] m and roll [-pi, pi] rad. The
lift intent bound deliberately remains below the XML actuator's 0.160 m limit.
Both jaw outputs are identical; asymmetric input is invalid rather than averaged.

The existing wrist is a **bounded** local-Z hinge with +/-pi joint and control
limits. Consecutive raw roll samples are unwrapped using shortest-arc differences.
The continuous internal roll target is clamped to [-pi, pi] before filtering;
the actuator-facing output is never modulo-wrapped. For example, +179 to -179
degrees is interpreted as +179 to +181 degrees, which stops at +180, rather than
requesting a 358-degree reverse movement. Further human turns remain saturated
until the hand unwinds; the live raw-angle trace can differ by a full revolution
from the bounded output. Exactly 180 degrees of sample-to-sample change uses
the negative arc deterministically. Motion of >=180 degrees between frames is
inherently ambiguous and cannot be recovered by this unwrap rule.

## Invalidity, timing and recovery

The conditioner starts disarmed. `arm(seed)` is explicit and emits nothing until
a fresh valid observation arrives. That first output equals the bounded seed;
subsequent movement obeys elapsed-time filtering and slew limits. Invalid raw
commands, missing/nonfinite values, duplicate/non-monotonic timestamps and gaps
over the configured maximum all return invalid commands with **None** values,
clear all dynamic filter/unwrap state and disarm. No automatic re-arm occurs.
The timestamp-order guard survives reset, but no elapsed invalid time is used
for filtering or slew. The gap default is 0.25 s; lowering it makes conditioning
stricter. Raising it cannot bypass H4.1's unchanged raw 0.25 s tracking-gap gate.

The existing calibration and handedness locks remain in the raw session. Restore
the same single hand and press Space after interruption. The demo explicitly
seeds recovery from its last valid conditioned output (stored outside the filter
only as a re-arm reference), or the current raw command at first arming. That
old reference is never emitted while tracking is invalid, and is never advanced
through the invalid interval. Calibration/reset also clears the filter; a later
Space re-arm uses the same demo reference policy. Pure undefined roll twist can
disarm conditioning even when H4.1's tracking flag remains present.

**H4.3 must synchronize the seed to measured actuator state before enabling any
robot commands**, including initial startup. A webcam-side reference is not
evidence that a robot stayed at its last position. Future integration must also
check message freshness and actuator state; there is no robot connection here.

## Adjusting parameters and recording

Triples are always pinch, lift, roll, with SI units:

```powershell
.\.venv\Scripts\python.exe -B -m grip.webcam_demo --cutoffs 3 2 2 --deadbands 0.0003 0.001 0.0174533 --slew-rates 0.020 0.050 0.8 --max-gap 0.25
```

Optionally append `--csv .\h42-trial-01.csv` for a short manual trial, ending
with Q. Recording is disabled by default. A CSV is created exclusively; existing
files are refused rather than overwritten. Rows contain monotonic seconds,
raw/conditioned validity and reasons, symmetric jaw/lift values in metres, roll
and internal unwrapped roll in radians, and measured processing FPS. Invalid
signals are empty cells, not zeros. The console retains the H4.1 top-level raw
fields and adds nested conditioned values and FPS. FPS is recent completed-frame
throughput, including prior loop overhead; it is not isolated inference timing.

Manual tuning:

1. Calibrate, arm, then hold still for 5-10 s. Observe raw/conditioned traces and
   verify Space pause/resume and deliberate tracking loss/re-arm before motion.
2. Move one intended axis at a time. Cross-axis motion visible in the raw traces
   is a measurement/gesture issue; independent filters do not decouple it.
3. Lower one cutoff if jitter dominates; raise it if lag dominates. Adjust only
   that channel, keeping other settings fixed. Choose deadband just above the
   unwanted stationary command variation, recognizing the lost fine resolution.
4. Make deliberate slow and fast motions to check slew limiting. Test +179/-179
   crossings and unwinding explicitly. Compare short CSV trials using distinct
   filenames and record the CLI settings; do not call these defaults optimized.

## Focused checks and limits

```powershell
.\.venv\Scripts\python.exe -B -m pytest -q -p no:cacheprovider tests/test_intent.py tests/test_conditioning.py
```

All 78 focused tests passed. Tests cover the unchanged raw pipeline plus exact constant/step responses,
independent cutoffs, variable intervals, deadband behavior, both-direction slew,
roll wrap/limits/multiple turns, invalid commands, clock faults and manual
tracking recovery. A minimal in-memory demo smoke check covers rendering and CSV
formatting also passed; live jitter, latency, Space ergonomics and cross-axis coupling still
require manual validation. Low FPS can alias motion, trigger gap invalidation or
leave cutoffs above the available signal bandwidth. No One Euro, Kalman, learned
filter, outlier-rejection framework, automatic recovery, robot controller,
mechanical change or persistent configuration system was added.
