# H4.1 standalone raw webcam intent

The mathematical operations and mirror-before-inference convention were adapted
directly from the inspected, manually validated `hand_test.py` and `roll_test.py`
under `$env:TEMP\grip-handtracking`. The existing Hand Landmarker asset is used
in place; nothing is copied, downloaded or installed. The MuJoCo model, M1.1
wrist implementation, baseline experiments and existing gesture filter are
unchanged. This interface has no simulation, robot or hardware connection.

## Launch and calibration

From PowerShell:

```powershell
Set-Location C:\Engineering\01_Active_Projects\GRIP
.\.venv\Scripts\python.exe -B -m grip.webcam_demo --model "$env:TEMP\grip-handtracking\hand_landmarker.task"
```

Camera index defaults to zero; add `--camera 1` to select another device. The
existing environment supplies OpenCV 5.1.0, MediaPipe 1.5.0, NumPy 2.3.0 and
SciPy 1.18.0. The model path also defaults to the TEMP location above.

Use one hand. Hold each pose for approximately 0.6 s, then press its key while
the webcam window has focus. The observation window must contain at least eight
valid samples spanning 0.25-0.60 s, with no gap over 0.25 s. Calibration uses
arithmetic means for pinch/lift and SciPy's quaternion rotation mean for neutral
orientation. Live commands use the current raw observation, not these averages.

| Key | Action |
|---|---|
| 1 | Capture closed pinch |
| 2 | Capture open pinch |
| 3 | Capture neutral palm orientation |
| 4 | Capture lower lift position (wrist lower in image) |
| 5 | Capture upper lift position (wrist higher in image) |
| R | Clear calibration, observation history and hand lock |
| Space | Pause/resume, or explicitly re-arm after interrupted tracking |
| Q | Quit and release camera |

Calibration can be entered in any order. Pinch endpoints must be nonnegative,
finite and separated by at least 0.10 in normalized ratio, with open > closed.
Lift endpoints must lie inside [0, 1], with lower image y exceeding upper image
y by at least 0.10. These are simple calibration usability thresholds, not
statistical outlier filters. A rejected capture leaves all prior calibration
values unchanged. Commands remain invalid until all five captures are present.

The first accepted capture locks reported handedness (Left or Right). The
detector requests up to two hands so ambiguous multi-hand frames can be refused.
Missing, malformed, wrong-hand or multi-hand observations, or processing gaps
over 0.25 s, invalidate commands and clear the window. During a calibrated
session they also latch a re-arm requirement: restore the same single hand,
then press Space. Pause likewise invalidates output while keeping calibration.
R permits starting with a different hand. Handedness is not biometric identity;
the system cannot prove that two people showing the same handedness are the
same person. Explicit re-arming prevents silent reacquisition after a detected
interruption, but cannot guarantee identity through an undetected substitution.

## Mathematics and validity

World XYZ landmarks supply `d = ||p4-p8||` and `s = ||p0-p9||` in estimated metres.
The normalized pinch ratio is `r = d/s`; degenerate palm scale is invalid.
For calibrated closed/open ratios `c,o`, each symmetric jaw command is
`0.034 * clip((o-r)/(o-c), 0, 1)` metres. This does not call the existing filtered
`Gesture` class.

Using image-normalized wrist height `y`, calibrated lower/upper heights `b,t`,
lift is `0.130 * clip((b-y)/(b-t), 0, 1)` metres. Image y increases downward;
moving the wrist upward therefore increases the lift command.

The palm frame is built from world landmarks:
`z = unit(p9-p0)`, `y = unit(z cross (p17-p5))`, `x = unit(y cross z)`.
Columns `[x,y,z]` form a right-handed rotation matrix. With neutral rotation
`R0` and current `R`, convert `R0.inv()*R` to SciPy quaternion `(qx,qy,qz,qw)`.
The normalized `(qz,qw)` projection gives the Z twist, with angle
`2*atan2(qz,qw)`. The command is wrapped to [-pi, pi), in radians; exact pi uses
-pi consistently for both quaternion signs. Roll is relative to the calibrated
palm's longitudinal Z axis, not a camera Euler angle or a robot frame transform.
The transverse 180-degree swing singularity (`hypot(qz,qw) < 1e-8`) is invalid.

`IntentSession.update` takes strictly increasing monotonic seconds. The demo
uses `time.monotonic_ns()` and increasing integer millisecond timestamps for
Tasks VIDEO inference. The UI displays numbered landmarks, measured pinch,
normalized ratio, jaw/lift bars, a circular roll indicator, calibration status,
tracking status and command validity. Bars and indicator show N/A when the
complete command is invalid. Console JSON at roughly 2 Hz includes `valid`,
`reason`, and `left/right/lift/roll`; all command values are `null` when invalid.
Valid zeros remain numeric zeros. Old commands are never silently replayed or
replaced by zeros on tracking loss. Consumers must check validity and freshness;
the console is a manual diagnostic, not a real-time transport.

## Verification and limits

```powershell
.\.venv\Scripts\python.exe -B -m pytest -q -p no:cacheprovider tests/test_intent.py
```

All 46 focused deterministic tests passed. In-memory OpenCV rendering checks
also passed for both valid and invalid command overlays. The tests cover window validation and atomic capture failure,
endpoint separation, saturation and mapping, scale-normalized 3D distance,
synthetic palm-frame rotations, swing-twist decomposition, quaternion sign and
angle boundaries, degenerate/nonfinite input, valid zeros versus invalid values,
hand locking, tracking-loss latching, pause/resume and reset. The existing model
also loaded successfully in Tasks VIDEO mode and processed two synthetic blank
frames with zero detected hands. These are software checks; unified live-camera
ergonomics and command quality still require manual validation.

Raw landmarks and commands will jitter; there is no One Euro filter, command
smoothing, advanced outlier rejection, pose-quality estimator or angle unwrap.
Roll jumps across +/-pi by design. Very foreshortened/occluded palms can yield
poor orientation even if not exactly degenerate. World distances are inferred
by a monocular model and are not calibrated physical measurements. The mirror
convention and relative roll sign match the source scripts; no physical robot
axis correspondence is claimed. Low frame rates can fail the window/gap rules.
Calibration exists only in memory. No unrelated mechanical tests were rerun.
