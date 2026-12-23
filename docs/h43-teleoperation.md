# H4.3 live webcam-to-MuJoCo teleoperation

Simulation only. No model, servo gain, force limit, friction or mechanical changes.
The existing free object is the grasp target. Nothing is installed or committed.

```powershell
Set-Location C:\Engineering\01_Active_Projects\GRIP
.\.venv\Scripts\python.exe -B -m grip.teleop --model "$env:TEMP\grip-handtracking\hand_landmarker.task"
```

This opens the mirrored webcam interface and passive MuJoCo viewer together.
Either window can receive 1-5, Space, R and Q; avoid pressing a key in both windows
for the same action. Closing either window or Ctrl+C also shuts down the app.
The native viewer is for inspecting the scene; its actuator sliders are overwritten
by the application's references. Do not use its native reset/physics controls
during a teleoperation trial. R clears hand calibration while holding the current
simulation reference; it deliberately does not reset or teleport the model.

## Manual demonstration

1. With one hand, hold each pose for about 0.6 s and capture 1 closed pinch,
   2 open pinch, 3 neutral roll, 4 lower lift, 5 upper lift. Physics continues
   throughout calibration, holding the startup references.
2. Return the hand to the lower lift position, open pinch and neutral roll.
   Press Space. A fresh post-arm camera frame is required before motion starts.
3. Close pinch gradually and wait for the jaws to contact the object. Raise the
   hand to lift, then rotate the palm to turn the complete gripper and object.
4. Press Space to pause. Targets hold while physics continues. Restore the same
   calibrated hand and press Space to resume. Test removing the hand and restoring
   it: no automatic recovery occurs. Use Q or close either window to finish.

## Mapping and update loops

`left_cmd` / `right_cmd` are unit-gear position servos on `left_slide` / `right_slide`.
Both joint coordinates increase inward in metres, although their local axes are
+x and -x. Symmetric conditioned jaw intent maps to the same bounded coordinate
for both actuators. `lift_cmd` is vertical slide displacement in metres, not world
height: the carriage starts at z=0.035 m. The intent maximum remains 0.130 m,
inside the XML's 0.160 m control limit. `roll_cmd` is a unit-gear hinge position
target in radians about local +z, bounded to [-pi, pi]. It is not a continuous
motor. Existing position gains, damping, torque/force saturation and 2 ms physics
timestep are unchanged. The bridge verifies the named transmissions and position
servo gain/bias, rather than relying on actuator or qpos ordering.

Actual joint position is not the commanded reference under gravity or contact.
On interruption, the bridge retains the **last applied servo targets**, not zero
or freshly sampled jaw positions, thereby preserving the existing contact preload.
Physics/inertia may still settle; this is a position-servo hold, not an attachment
or guarantee against slipping. Before first arming, the bounded original XML
control references are held.

Space samples measured joints under the physics lock. The conditioning seed is
the bounded mean of the two inward jaw coordinates, lift displacement and bounded
roll angle; no sign inversion or world-height offset is applied. Existing H4.2
filter state is reset. Because a measured seed can differ from held targets,
the actuator-facing bridge also limits target increments at each physics step
using the same configured slew rates. Arm/submit operations themselves do not
change controls. This avoids an instantaneous loss of jaw preload or gravity
support while allowing the new intent to take over gradually. Recovery can still
change grasp force as targets evolve; no force-adaptive controller is added.

The camera and Tasks VIDEO inference run in a spawned process with a single
replaceable result slot. Capture timestamps are monotonic and precede inference;
late results cannot renew freshness by using delivery time. A paced physics thread
steps independently at 500 Hz nominal. The main thread polls camera results,
reuses `IntentSession`, `IntentConditioner` and the existing OpenCV overlay, handles
keys and synchronizes the passive viewer under the same lock as stepping.
The passive viewer accesses model/data during sync ([MuJoCo Python documentation](https://mujoco.readthedocs.io/en/stable/python.html)).
Slow inference never holds the physics lock. If the machine falls behind, physics
retains the fixed timestep and reports reduced real-time speed instead of an
unbounded catch-up burst. This is soft real-time desktop scheduling.

The physics-side 0.25 s watchdog latches HOLD on stale commands. Invalid, future,
duplicate and non-monotonic packets are refused; fresh in-flight frames captured
before an arm request are ignored. Invalid raw intent, pause, reset and accepted
calibration changes also disarm. The main loop invalidates the raw display during
camera stalls; the physics watchdog is independent of that display loop. Shutdown
joins physics, requests camera exit and terminates only its own camera process if
native capture/inference remains blocked after two seconds.

## Parameters and diagnostics

Teleoperation defaults are jaw cutoff **0.8 Hz**, deadband **0.0005 m**, slew
**0.020 m/s**; lift **2 Hz / 0.001 m / 0.050 m/s**; roll **2 Hz / 0.0174533 rad /
0.8 rad/s**. They remain provisional. The standalone webcam demo still defaults
to 3 Hz and 0.3 mm for jaws. Existing CLI triples, `--camera`, `--max-gap`, and
`--csv NEW_FILE.csv` are shared; `--stale-seconds` configures the bridge watchdog.
H4.1's unchanged 0.25 s raw gap gate still applies. CSV is disabled by default
and never overwrites an existing file. It adds actual joint positions, applied
servo targets, hold/arm status, simulation time and performance to the H4.2 fields.

The webcam overlay shows raw/conditioned intent, actual simulated joints, arm/hold
status, camera FPS, physics Hz and real-time factor; terminal JSON also includes
applied targets and actuator efforts (N for slide axes, N m for roll). Data are
read-only observations, not feedback for an adaptive grasp controller.

## Focused verification and limitations

```powershell
.\.venv\Scripts\python.exe -B -m pytest -q -s -p no:cacheprovider tests/test_intent.py tests/test_conditioning.py tests/test_teleop.py
```

The headless smoke sequence runs 9 simulated seconds with 33 Hz synthetic intent
and 500 Hz physics. It closes jaws, lifts the existing object and commands 0.8 rad
roll, then tests pause and measured-state recovery. Measured final joints were
0.020184/0.020184 m jaws, 0.089072 m lift and 0.7920 rad roll; object COM height
was 0.114401 m. Peak efforts were 6.787/6.787 N jaws, 8.962 N lift and 0.007471
N m roll. Maximum per-step target increments were 0.04 mm jaws, 0.10 mm lift and
0.0016 rad roll. No MuJoCo warnings occurred. Bridge tests also cover mapping,
bounds, stale rejection, invalid inputs, last-reference hold, post-arm freshness,
independent threaded stepping, latest-only transfer and bounded worker shutdown.

Synthetic physics and CLI tests do not establish successful live hand operation;
the two-window webcam demonstration still needs manual acceptance. Noisy
intermediate pinch, fingertip self-occlusion causing false maximum closure,
cross-axis coupling and provisional tuning remain. Roll stops require unwinding
as in H4.2. Slew limits do not bound acceleration or guarantee grasp retention.
There is no occlusion correction, slip detection, force adaptation, shared
autonomy, robot hardware or ROS integration.
