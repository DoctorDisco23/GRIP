# GRIP
### Physics-Based Shared-Autonomy Robotic Manipulation

**A webcam-controlled simulated gripper that shares grasp-force regulation with the operator.** Human hand motion requests closure, lift and axial wrist rotation; contact feedback adjusts compression to retain a grasp without always applying the full manual position demand.

Built in Python with MediaPipe, OpenCV and MuJoCo. The project integrates calibrated hand geometry, independently paced physics, simulated contact sensing, temporal grasp-state estimation and a bounded adaptive outer loop around existing position servos.

**Research demonstrator · simulation only.** No physical robot, tactile sensor validation, human-subject evaluation or production-readiness claim. Automated integration is verified; live adaptive webcam operation still needs manual acceptance. The controller reduces force in a retained development case but drops the object under stronger disturbances.

![Existing GRIP model under scripted grasp, lift and roll commands](assets/simulation.png)

*MuJoCo rendering of the implemented model; not hardware. Blue carriage, grey jaws, orange free rigid object. See [render provenance](docs/publication-verification.md).*

## Why shared autonomy?

A position-controlled jaw can squeeze harder than necessary because servo tracking error becomes contact force. For a symmetric vertical grasp, the ideal static condition is `2 μ N ≥ mg`. At 0.15 kg and μ = 0.6, each pad needs approximately 1.23 N before adding margin. More compression increases friction capacity, but also increases load. A fixed closure command cannot adapt that tradeoff as friction or external loading changes.

GRIP investigates whether local force feedback can reduce unnecessary compression while keeping high-level motion under human control. It deliberately uses a bounded parallel gripper, vertical stage and axial wrist rather than implying a general robot-arm planner. Position mode provides the comparison baseline; adaptive mode changes the outer jaw reference, leaving mechanics, inner servo gains and physics unchanged.

## Architecture

```mermaid
flowchart TD
    H[Webcam: mirrored RGB] --> C[Camera process: MediaPipe Tasks VIDEO]
    C --> Q[Latest-only result slot / capture timestamps]
    Q --> I[Hand geometry + five-pose calibration]
    I --> F[Low-pass / deadband / unwrap / slew limits]
    F --> B[Freshness watchdog + explicit arm / HOLD]
    B --> A[Position baseline or adaptive force outer loop: 50 Hz]
    A --> P[Bounded jaw / lift / roll position references]
    P --> M[MuJoCo: 2 ms fixed timestep / position servos]
    M --> S[Simulated contact measurement: 100 Hz]
    S --> E[Temporal grasp-state and friction-risk estimator]
    S --> A
    E --> A
    M --> V[Passive viewer / OpenCV overlay / optional CSV]
    E --> V
    M -. measured joints for explicit re-arm .-> B
```

Camera inference runs in a separate process with a replaceable single-result slot, avoiding an accumulating stale-frame queue. Physics steps independently at a nominal 500 Hz; viewer access and physics share a lock. This is soft real-time desktop execution, not a hard scheduling guarantee. [Bridge design](docs/h43-teleoperation.md).

## Engineering design

**Hand intent and calibration.** MediaPipe world landmarks give thumb–index distance divided by wrist–middle-knuckle distance, reducing sensitivity to hand scale. Closed/open pinch, neutral palm orientation and lower/upper image height are captured over short valid observation windows. Pinch maps to equal inward jaw coordinates in `[0, 34] mm`; lift maps to `[0, 130] mm`. A palm-frame quaternion swing–twist decomposition supplies neutral-relative axial roll, bounded to ±π. Ambiguous multi-hand input, wrong handedness, degenerate geometry and missing tracking invalidate commands. Handedness is a continuity check, not biometric identity. [Geometry and assumptions](docs/h41-intent-interface.md).

**Signal conditioning.** Each command channel uses elapsed-time first-order filtering, `α = 1 − exp(−2πfc Δt)`, output deadband and a slew bound. Teleoperation jaw defaults are 0.8 Hz, 0.5 mm and 20 mm/s; lift uses 2 Hz, 1 mm and 50 mm/s; roll uses 2 Hz, 1° and 0.8 rad/s. Roll unwrapping prevents a ±π boundary crossing from demanding a reverse revolution, but the bounded joint requires unwinding. These provisional settings trade jitter against lag; velocity bounds do not bound acceleration. [Conditioning](docs/h42-conditioning.md).

**Physics and position servos.** The XML contains a free 0.15 kg object, two opposed jaw slides, vertical lift and a motorised axial wrist. Both jaw coordinates increase inward despite opposite local axes. MuJoCo uses a 2 ms timestep, implicitfast integration, elliptic friction cones and 10 NoSlip iterations to address observed contact creep. Position servos apply effort from reference error with damping and actuator limits; references are not joint positions. The jaws use 1000 N/m proportional gain, 12 N·s/m damping and ±30 N actuator bounds. Contact load is a physical solver outcome, not a prescribed force or artificial object attachment. [Model](docs/model.md), [contact solver investigation](docs/m1-contact-solver.md), [wrist validation](docs/m11-wrist-roll.md).

**Contact sensing and friction utilisation.** Native solved contact wrenches are transformed using contact-frame and geom-order conventions into forces on the object. Pad loads, tangential magnitudes, centroids and contact-point relative velocities are aggregated without cancelling opposing tangential loads. Sliding-cone utilisation is `U = sqrt((T1/(μ1 N))² + (T2/(μ2 N))²)`; reserve fraction is `1 − U`. Undefined low-load ratios remain undefined. Solver forces and friction coefficients are idealized simulated sensing, not real instrument measurements. [Contact details](docs/h51-grasp-sensing.md).

**Grasp stability estimation.** A hysteretic, persistence-based estimator emits FREE, UNILATERAL, BILATERAL, STABLE, MARGINAL, SUSPECTED_SLIP and LOST. Slip warnings require relative contact motion corroborated by friction/load risk; motion alone is insufficient. Raw opening intent distinguishes release from unexpected loss. STABLE means qualified local evidence, not proof of force closure. Scalar friction budgeting does not establish full six-dimensional wrench closure. [Estimator and evaluation](docs/h52-grasp-estimation.md).

**Adaptive force control.** At 50 Hz, an outer integral-like loop adjusts symmetric position references from the difference between requested and minimum filtered pad normal load. A 2 s decaying tangential-load envelope and per-contact friction determine the load request with safety factor 1.6; nonzero acquisition/retention floors avoid treating unloaded contacts as sufficient grip. Local measured target-to-load slope (about 976 N/m in commissioning) informed a slower outer-loop gain. Applied references seed each increment, avoiding hidden integral windup. Rate, correction and working-target limits constrain intervention; unilateral contact inhibits blind autonomous inward motion. The default 8 N/pad setting is a feedback guard, not a hard physical force cap. Human opening intent and HOLD override adaptation. Runtime control does not read object mass, pose, velocity or evaluator slip labels. [Control law, parameters and failures](docs/h53-adaptive-grasp.md).

**Tracking loss.** Invalid or stale packets latch HOLD; the physics watchdog defaults to 0.25 s. The last applied position references freeze while physics and contact estimation continue. Recovery requires restoring valid input and explicitly pressing Space; measured joints seed conditioning and actuator-facing slew limits prevent reference jumps. HOLD preserves preload references, not object retention. It also freezes adaptation, including autonomous unloading. No automatic reacquisition or safety-rated stop is claimed.

## Install

Run from the repository root. Python 3.13.1 on Windows is the verified environment; a webcam and graphical desktop are needed only for interactive use. No dedicated GPU is required for headless simulation.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
# Optional webcam interface; includes the base requirements:
python -m pip install -r requirements-webcam.txt
```

Core dependencies are NumPy, SciPy, Matplotlib and MuJoCo; pytest supports verification. The optional interface uses MediaPipe Tasks and OpenCV contrib. Pins match the inspected publication environment; a fresh isolated install was not performed. Avoid installing multiple OpenCV wheel distributions into the same environment. See [exact environment and caveats](docs/publication-verification.md). On POSIX activate with `source .venv/bin/activate`; interactive macOS passive-viewer execution may require MuJoCo's `mjpython` launcher and is not verified here.

### External hand model

Acquire the MediaPipe Hand Landmarker model separately; binaries are intentionally excluded from Git. See Google's [Hand Landmarker guide](https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker?tab=Python) and [official Python example](https://github.com/google-ai-edge/mediapipe-samples/blob/main/examples/hand_landmarker/python/hand_landmarker.ipynb) for upstream model terms and usage.

```powershell
New-Item -ItemType Directory -Force models
Invoke-WebRequest -Uri 'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task' -OutFile models/hand_landmarker.task
Get-FileHash models/hand_landmarker.task -Algorithm SHA256
```

Record the downloaded hash with your experiment; the historical local model hash was not recorded. Pass `--model` explicitly: the code's historical default points into the local TEMP directory and is not portable. The MuJoCo geometry is included as `assets/gripper.xml` and requires no external mechanical model.

## Run and controls

```powershell
# Headless verification and one matched native-physics comparison
python -B -m pytest -q -p no:cacheprovider
python -B -m grip.adaptive_demo --scenario recovery
# Position baseline or shared force regulation
python -B -m grip.teleop --model models/hand_landmarker.task --grasp-mode position
python -B -m grip.teleop --model models/hand_landmarker.task --grasp-mode adaptive
# Hand interface without simulation
python -B -m grip.webcam_demo --model models/hand_landmarker.task
# Optional new telemetry file (existing paths are refused)
python -B -m grip.teleop --model models/hand_landmarker.task --csv recordings/session-01.csv
```

Create `recordings/` before logging. Use `--camera 1` if required. `--force-setting max_normal_N=6` and `--grasp-threshold slip_persist_s=0.10` illustrate exposed commissioning settings; tuning changes the experiment and must be recorded.

| Key | Action |
|---|---|
| 1 / 2 | Capture closed / open pinch |
| 3 | Capture neutral palm orientation |
| 4 / 5 | Capture lower / upper lift |
| Space | Arm, pause or explicitly re-arm after interruption |
| A | Toggle position/adaptive mode in teleoperation |
| R | Clear calibration and hold current references; does not reset physics |
| Q | Quit; closing either window also shuts down |

Hold each calibration pose steadily for about 0.6 s. After all five captures, return to low lift, open pinch and neutral roll; press Space, close gradually, then lift and rotate. Test tracking loss at low height. The native viewer's sliders are overwritten during teleoperation; use the application controls. Webcam pinch noise, occlusion and cross-axis coupling remain known limitations.

Additional deterministic demonstrations: `python -m grip.contact_demo`, `python -m grip.stability_demo`, and `python -m grip.adaptive_demo --scenario abrupt` (or `excess`, `infeasible`). `--characterize` performs slope commissioning plus paired trials. Historical baseline runner `python -m grip.experiment --engine mujoco --scenario nominal --view` writes into `results/mujoco/` and **overwrites matching retained artifacts**; run it in a disposable copy to preserve evidence. The reduced engine is a separate SciPy diagnostic, not equivalent contact-engine validation.

## Experimental evidence

These are deterministic development scenarios, not held-out statistics. Paired adaptive trials share initial state and scripted acquisition, lift at 4 s, 90° roll at 7 s, tracking HOLD at 8.8–9.4 s, disturbance at 11.5 s and release at 14.5 s. Only the outer grasp mode changes. The controller uses simulated contact feedback; evaluation independently uses object motion relative to the wrist. Downward speed >2 mm/s for 30 ms defines slip; subsequent speed <0.5 mm/s for 200 ms with retention defines recovery. Reported latency is the start of that subsequently confirmed recovery interval.

| Development case | Position baseline | Adaptive mode |
|---|---|---|
| Friction μ 0.60 → 0.31 | Retains, mean 6.816 N/pad | Retains, mean 2.837 N/pad; peak 4.665 N; 0.209 mm slip, 40 ms recovery |
| Abrupt μ 0.60 → 0.25 | Retains at approximately 6.816 N/pad | Drops; unilateral contacts inhibit corrective closing |
| Excess initial compression | Retains at approximately 13.666 N/pad | Retains; mean 2.789 N/pad, inherited peak 13.666 N; 0.49 s above 8 N after enable |
| μ 0.60 → 0.15, 4 N limit | Retains at approximately 6.816 N/pad, exceeding comparison limit | Drops with warning; peak 3.806 N; static requirement 4.905 N/pad exceeds cap |

Means use 6.5–14.5 s, except excess uses 3–14.5 s including unloading. Failed-run means must not be interpreted as force-efficiency improvements. In the retained recovery pair, mean load is approximately **58% lower**; settled pre-disturbance load is 2.111 versus 6.816 N/pad (approximately **69% lower**). These are different windows. Baseline spends more force and retains greater disturbance robustness. The representative recovery pair was rerun for publication and reproduced these rounded values; other rows are preserved H5.3 observations, not newly rerun results.

The H5.2 unloading scenario recorded 120 ms suspected-slip latency and 130 ms contact-loss latency against independent motion/geometry labels. Zero false/missed target events in its two development scenarios is not a general accuracy estimate. [Full methodology and thresholds](docs/h52-grasp-estimation.md).

![Retained native MuJoCo nominal baseline trace](results/mujoco/comparison.png)

*Existing scripted B0 nominal artifact: object height, maximum pad normal force and object displacement relative to jaws. This plot is not an adaptive-controller comparison. Its summary records minimum hold height 147.661 mm, peak normal 7.249 N and successful release; the displacement column is a baseline proxy, not the later independent slip detector.*

The five [reduced-order traces](results/reduced/) are retained separately, including failed lift cases and artifact-prone low-friction re-contact spikes. Root H4/H5 CSVs preserve original camera-session telemetry; these are not hardware force logs or the matched scripted benchmark. [Evidence index](docs/README.md) explains provenance and historical milestone scope.

## Verification, limitations and reproducibility

Publication verification: **163 tests passed**, including native-physics integration, plus one position/adaptive recovery pair. [Verification record](docs/publication-verification.md) gives commands, versions and observations. Tests cover geometry/conditioning, contact transforms, hysteresis, force-loop bounds, stale input, reference hold and native simulation. No historical datasets were regenerated.

Known limits include idealized solver force/friction access, a single simple object and gripper geometry, provisional thresholds, noisy webcam intent, occlusion, bounded wrist travel, soft real-time timing, contact discontinuities and force-limit transients. Full wrench closure, acceleration-limited motion, learned occlusion recovery, general manipulation planning, ROS integration and physical hardware operation are not implemented. Noisy/unknown real friction or sensing can invalidate the simulated controller's assumptions. A strict unilateral-contact inhibit prevents blind squeezing but can also prevent recovery.

For reproduction, retain package/model hashes, XML, scenario inputs, mode, thresholds, camera settings and logs. Use new output paths, retain invalid intervals, and separate simulation time from wall time. Do not mix reduced/native results or infer statistical confidence from repeated deterministic runs. Historical reports preserve earlier implementation states; the current README and evidence index supersede their installation/status statements. Original development history and experimental failures remain available in Git.
