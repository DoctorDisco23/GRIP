# GRIP — Physics-Based Shared-Autonomy Robotic Manipulation

Research question: can physical shared autonomy improve grasp reliability and lower unnecessary contact forces relative to direct human aperture commands? M1 targets a vertical pick/hold/place cycle, not a general robot arm.

**Status: partial M1.** The reduced-order SciPy B0 experiment is executable and verified. The MuJoCo model and runner are implemented but NOT executed: pip could not resolve the package server; MuJoCo and MediaPipe were unavailable. No adaptive controller, hardware validation or human-subject evidence yet.

## Reproduce on Windows (PowerShell)

From this directory:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m grip.experiment --engine mujoco
.\.venv\Scripts\python.exe -m grip.experiment --engine mujoco --scenario nominal --view
.\.venv\Scripts\python.exe -m pytest -q
```

The current local venv is temporarily configured with system-site-packages to reuse available NumPy/SciPy/Matplotlib/pytest without installing globally. For a fresh isolated installation use the first two commands in a fresh directory. Existing environment: Python 3.13.1, NumPy 2.3.0, SciPy 1.18.0, Matplotlib 3.10.8, pytest 9.1.1; pinned MuJoCo 3.3.7 is a proposed dependency, not locally validated. No dedicated GPU needed for headless mode.

Offline diagnostic (already run):

```powershell
.\.venv\Scripts\python.exe -m grip.experiment --engine reduced
.\.venv\Scripts\python.exe -m pytest -q
```

The default engine is MuJoCo; missing dependency fails explicitly. The reduced engine is not a replacement for contact-engine validation. Scripted commands specify aperture and vertical translation; no feedback from the object enters B0. Interactive MediaPipe capture is deferred, but calibrated geometric command mapping, saturation, filtering and tracking-loss behaviour are implemented and tested in isolation.

## Files

- `assets/gripper.xml`: free rigid object, actuated symmetric slide jaws and lift axis, floor, frictional contacts and limits.
- `grip/commands.py`: deterministic B0 commands and gesture mapping.
- `grip/mjplant.py`: MuJoCo model adapter, logging, optional passive viewer.
- `grip/reduced.py`: explicitly limited SciPy LSODA diagnostic plant.
- `grip/experiment.py`, `experiments.json`: experiment runner, inputs, metrics and plotting.
- `results/reduced/`: actual diagnostic traces, summary CSV and comparison PNG.
- `docs/model.md`, `docs/research.md`: conventions, assumptions, evidence, evaluation roadmap.
- `tests/test_m1.py`: focused automated checks; MuJoCo test skips if absent.

## Next action

Install MuJoCo in the venv with network access, run the full-engine tests and inspect actual contact/video results. Resolve any discrepancies before declaring M1 complete. Do not start M2 until that gate passes.
