# Publication verification — 24 December 2026

Executed in the existing Windows environment using project `.venv/Scripts/python.exe`:

```text
python -B -m pytest -q -p no:cacheprovider
163 passed in 27.66s
python -B -m grip.adaptive_demo --scenario recovery
```

The representative 17 s matched position/adaptive pair completed in each mode.
Both retained the object and released it onto the table. Mean normal load over
6.5–14.5 s was 6.81556 N/pad in position mode and 2.83750 N/pad in adaptive mode.
Adaptive peak load was 4.66478 N/pad, downward relative displacement 0.209119 mm
and recovery latency 0.040 s. Both runs had zero force-limit samples above 8 N,
zero HOLD-reference changes and zero MuJoCo warnings. These reproduce the rounded
H5.3 recovery results. Stronger disturbance cases were not rerun for publication;
their recorded failures remain prominently disclosed in the README and H5.3.

Environment: Python 3.13.1; NumPy 2.3.0; SciPy 1.18.0; Matplotlib 3.10.8;
pytest 9.1.1; MuJoCo 4.2.0; MediaPipe 1.5.0; OpenCV contrib 5.1.0.95.
The existing environment also contains opencv-python 5.0.0.93. A clean installation
should use only the contrib distribution specified in `requirements-webcam.txt`
because both distributions provide the same `cv2` namespace. No packages were
installed during publication. Fresh isolated dependency resolution was not tested.
The previous MuJoCo 3.3.7 requirement was a historical proposed pin; the current
pin matches the successfully executed suite.

No new live webcam acceptance, human-subject study, hardware validation or complete
historical experiment sweep was performed. Automated tests include synthetic input
fixtures and native-physics integration; they do not establish real-hand robustness.

`assets/simulation.png` is an offscreen rendering of the existing MuJoCo model
after scripted position-servo grasp/lift/roll commands, not a hardware photograph
or a webcam screenshot. The rendering script is retained in
`scripts/render_publication.py`; it creates only the named new image, refuses
overwrite, and does not change the model or retained experiments.
