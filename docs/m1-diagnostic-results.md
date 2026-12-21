# M1 diagnostic results — 22 December 2026

Executed only the offline SciPy reduced plant. MuJoCo import/build/stepping and actual webcam capture remain untested. Five deterministic 5.5 s trials, same command timeline (except closure magnitude), downward 0.5 N disturbance at 2.8–3.1 s. The plot and raw CSVs are in `results/reduced`.

| Case | Mass kg | μ | q command mm | Hold success | Min hold z mm | Relative displacement mm | Peak normal N | Excess exposure N·s |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| Nominal | 0.15 | 0.60 | 27 | Yes | 148.74 | 0.784 | 6.64 | 0 |
| Slippery | 0.15 | 0.06 | 27 | No | 24.90 | 125.79 | 56.99* | 0.235* |
| Heavy | 0.60 | 0.60 | 27 | Yes | 142.91 | 3.821 | 6.64 | 0 |
| Overclose | 0.15 | 0.60 | 34 | Yes | 149.06 | 0.388 | 13.27 | 11.62 |
| Underclose | 0.15 | 0.60 | 19 | No | 24.90 | 125.79 | 0 | 0 |

*Low-friction re-contact spike during descent is an artifact-prone result of discontinuous overlap gating, not a reliable force prediction. The static grip normal prior to lift is approximately 6.63 N per pad. At μ=0.06, total vertical friction capacity ≈0.80 N, below 1.47 N weight even without disturbance; failure to lift has a physically plausible explanation. Underclose target never reaches geometric first contact (20 mm). Nominal versus overclose gives similar task success despite roughly doubled normal force. The 10 N excess threshold is illustrative; no damage validation. Heavy object succeeds with more creep under regularized friction. None of these trials dropped an already lifted object by the defined criterion; two were failures to lift. All ended released at the support. These findings motivate force adaptation but do not prove its value.

Verification: 7 tests passed, 1 skipped (full MuJoCo engine). Nominal trajectories are exactly repeatable in this environment and remain within 0.5 mm in z when the maximum solver step is halved. Finite outputs, tested actuator effort and Coulomb bound, gesture edge cases and physical configuration checks. Per-trial observed runtime about 0.33–0.44 s in initial run (not a real-time or end-to-end latency measurement). No hardware or webcam tests.

Environment inspection: Windows reported build 26300, Python 3.13.1, 18 logical CPUs, Intel family 6/model 170; CIM denied access so exact installed CPU name and RAM were not independently verified (target is user-provided Core Ultra 5 125H/16 GB). Git 2.50.1 available. MinGW g++ exists but fails to launch with a DLL relocation error; MSVC cl not on PATH. Existing packages numpy 2.3.0, scipy 1.18.0, matplotlib 3.10.8, pytest 9.1.1, OpenCV 5.0.0.93. No MuJoCo, MediaPipe, PyBullet or alternate installed physics engine found. Fresh venv dependency install failed DNS resolution; reused existing scientific packages via project-local venv with system-site-packages. No unrelated environments modified and no global dependencies installed.

M1 closure gate: install pinned MuJoCo, execute full engine on identical scripted cases, check contact forces, object pose, deterministic reproduction, timestep sensitivity, visual sequence and release; record deviations from reduced model. Optional webcam capture may remain deferred if unavailable. Do not claim M1 complete until headless MuJoCo contact grasp is verified.
