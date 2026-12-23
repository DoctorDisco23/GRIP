# Documentation and evidence map

The root [README](../README.md) describes the current integrated implementation.
Milestone notes below are preserved development records: statements about deferred
features, temporary paths, dependencies and 'nothing committed' apply at the time
of that milestone, not to the current publication. Use the root installation
instructions and pass an explicit model path on a new machine.

| Area | Engineering record | Supporting implementation/evidence |
|---|---|---|
| Mechanics and baseline | [Model](model.md), [research plan](research.md) | `assets/gripper.xml`, `experiments.json` |
| Reduced-order diagnostic | [M1 results](m1-diagnostic-results.md) | `results/reduced/`: five raw traces, summary and plot |
| Native contact solver | [M1 contact](m1-contact-solver.md) | `scripts/verify_contact_hold.py`; `results/mujoco/` is the retained nominal baseline artifact |
| Motorised wrist | [M1.1](m11-wrist-roll.md) | `scripts/verify_wrist_roll.py` |
| Hand geometry and calibration | [H4.1](h41-intent-interface.md) | `grip/intent.py`, `grip/webcam_demo.py` |
| Signal conditioning | [H4.2](h42-conditioning.md) | `grip/conditioning.py`; root `h42-trial-01.csv`, `h42-trial-02.csv` |
| Camera/physics bridge | [H4.3](h43-teleoperation.md) | `grip/camera.py`, `grip/teleop.py` |
| Simulated contact sensing | [H5.1](h51-grasp-sensing.md) | `grip/contact.py`; root `h51-trial-01.csv` |
| Observational estimator | [H5.2](h52-grasp-estimation.md) | `grip/stability.py`; root `h52-trial-01.csv` |
| Adaptive outer loop | [H5.3](h53-adaptive-grasp.md) | `grip/adaptive.py`, paired `grip/adaptive_demo.py`; root `h53-trial-01.csv` |
| Publication verification | [Verification](publication-verification.md) | Current checks and exact environment |

Root trial logs are original camera-session telemetry, not independent hardware
force measurements or the deterministic paired benchmark. Their names and contents
are retained so provenance remains traceable. Monotonic timestamps are not wall
clock dates. They contain command validity, interruptions and imperfect operation;
do not discard invalid intervals to present an inflated success rate.

The MuJoCo baseline plot and CSV predate later integrated work; they are not
adaptive-controller measurements. Reduced-order contact spikes have known modeling
limitations described in M1. Do not pool the two engines as one benchmark.

No research data or historical reports were removed during publication. Caches,
virtual environments, local checkout tools and external inference binaries are
excluded from Git. No camera footage of a person is included.
