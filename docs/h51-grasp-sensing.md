# H5.1 native simulated grasp sensing

Launch the existing teleoperation application with the new diagnostics:

```powershell
Set-Location C:\Engineering\01_Active_Projects\GRIP
.\.venv\Scripts\python.exe -B -m grip.teleop --model "$env:TEMP\grip-handtracking\hand_landmarker.task"
```

Calibration 1-5, Space arm/pause/re-arm, R reset and Q quit are unchanged. Close
the jaws on the original object, squeeze further, lift, rotate, then open to
release. Watch L/R normal and tangential loads, maximum per-point friction usage,
bilateral force contact and relative tangential speed. The small five-second
normal-load plot uses cyan for left and magenta for right, with its scale labelled
in newtons. Remove the hand to confirm that sensing continues while teleoperation
holds its references. Existing conditioning options and defaults are unchanged.
Optional `--csv .\h51-trial-01.csv` adds sensing columns to the existing log;
recording remains off by default and existing files are never overwritten.

## Measurements and conventions

`grip.contact.GraspSensor` verifies named geom owners: `left_pad` on `left`,
`right_pad` on `right`, `object_geom` on `object`. Only either pad paired with the
object is aggregated, in either geom order. Table, bridge, self and other contacts
are excluded. Active constraint count is distinct from geometric candidate count.
The contact flag means summed compressive force > 1e-6 N; bilateral means both
flags, not proof of a secure grasp. Near-zero normalization uses a 1e-9 N guard.

For contact-frame wrench `f` returned by `mj_contactForce`, the frame matrix `C`
contains world normal/tangent axes as **rows**, with normal first. Force acting
on the object is `F_world = sign * C.T @ f[:3]`, where sign is +1 for object=geom2
and -1 for object=geom1. This follows MuJoCo's [contact force conventions](https://mujoco.readthedocs.io/en/stable/XMLreference.html#sensor-contact).
Compression is `N=max(f[0],0)` and tangent magnitude `T=hypot(f[1],f[2])`.

Each side reports `sum(N)`, `sum(T)`, vector `sum(F_world)` and its norm. Total
normal load is `N_left+N_right`; it is **not** the net force on the object. Signed
imbalance is `N_left-N_right`; normalized imbalance divides by total normal load
when defined. Representative position is the normal-load-weighted contact
centroid in world metres, not a wrench-equivalent single contact. Per-contact
positions, directions, full native wrenches and velocity vectors remain available
through `bridge.grasp.left_points/right_points` or `per_contact()`.
Native wrench components are three forces in N followed by three torques in N m;
the current three-dimensional contacts have no contact torque components.

For the model's elliptic sliding cone, per-point friction usage is
`U = hypot(T1/(mu1*N), T2/(mu2*N))`, using **data.contact[i].friction**, not an
assumed geom coefficient. At isotropic friction this reduces to `T/(mu*N)`.
The side summary is the maximum per-point U, so cancellation cannot mask a
saturated contact. No clipping at U=1 conceals solver deviations. N near zero
gives None. A zero-friction direction with zero force contributes zero; nonzero
force in that direction is undefined and gives None. Actual friction coefficient
ranges are exposed in summaries and CSV; the current contacts use 0.6/0.6.
Higher-dimensional torsional/rolling contacts and non-elliptic cones are explicitly
unsupported rather than silently assigned this sliding-only utilization.

Point velocity uses native world-oriented geom-centred rot:lin velocity:
`v(p)=v_geom + omega cross (p-p_geom)`. Object-minus-pad relative velocity is
projected onto the contact tangent plane. Per-point vectors and maximum per-side
speed are in m/s; the display converts to mm/s. This includes angular motion and
is **slip evidence**, not a slip classifier. With no active contact, position,
utilization and relative contact speed are None, while measured loads are zero.

## Sampling and verification

Sensors read immediately after every fifth `mj_step`: 100 Hz for the unchanged
2 ms timestep, without another forward solve. The existing implicitfast solver
caches force, contact geometry and body velocities from the **start** of that
integrated step. `grasp_solution_time_s` records that solve time, 2 ms behind
post-step simulation time. Velocities come from the same cached solve, not mixed
with newly integrated qvel. The display/history refresh at 20 Hz, independently
of inference. CSV retains camera-row semantics and monotonic camera timestamps;
its separate grasp simulation timestamp identifies the latest available sample.
It is not a 100 Hz force recording. Brief sub-10 ms force peaks can be missed.

Reproduce the deterministic, physics-driven headless demonstration:

```powershell
.\.venv\Scripts\python.exe -B -m grip.contact_demo
.\.venv\Scripts\python.exe -B -m pytest -q -p no:cacheprovider tests/test_contact.py
```

The 15 s synthetic sequence uses the existing bridge, slew limits, position
servos and free object; no qpos tracking, attachments or model changes. Its
window-averaged **measured simulation** results are:

| Stage | Left/right normal N | Left/right tangent magnitude sum N | Object |
|---|---:|---:|---|
| No pad contact | 0 / 0 | 0 / 0 | Table-supported |
| Initial force-bearing sample, 1.528 s | 0.3423 / 0.3423 | approximately 0 / 0 | Table-supported |
| Bilateral, 0.027 m jaw targets | 6.8157 / 6.8157 | 0.000063 / 0.000073 | Table-supported |
| Increased compression, 0.034 m | 13.6668 / 13.6651 | 0.01493 / 0.01625 | Table-supported |
| Lifted hold | 13.6659 / 13.6660 | 0.7511 / 0.7212 | Retained, COM >=0.115100 m |
| After 90-degree wrist rotation | 13.6659 / 13.6660 | 0.7604 / 0.7121 | Retained, COM >=0.115100 m |
| Deliberate release | 0 / 0 | 0 / 0 | Falls to table, COM 0.024983 m |

There are four active contact points per pad in loaded windows. Lifted maximum
per-point U was 0.09654/0.09231. Maximum relative tangential speed in that window
was 4.415e-7/2.489e-7 m/s; finite creep evidence does not establish harmful slip.

Sanity check: sum actual world contact vectors, including **separate external
support contacts**, and compare `F_grasp + F_external + m*g = m*a_COM` using the
existing object's free-body acceleration. Lifted net pad force was approximately
`(0,0,1.471500)` N with zero support, consistent with 0.15*9.81 N weight and tiny
acceleration. The 27.3319 N total normal load largely cancels horizontally. On
the table, support carries approximately 1.4715 N and pad vertical force is near
zero, even under compression. Thus tangent magnitude sums should not blindly be
equated to weight. The full vector residual was below 6e-15 N in reported windows;
this checks consistency within the same solver, not independent physical validity.

All 15 focused tests passed. Tests cover classification/order, transformed force signs, multiple-point
aggregation/cancellation, zero contacts, inactive candidates, friction ellipse
and zero capacity, angular point velocities against native Jacobians, finite
headless measurements, equilibrium, read-only sensing, CSV schema and overlay
rendering. Force is not inferred from actuator effort. These are simulator
measurements, not fabricated or calibrated tactile data. Webcam occlusion/noise,
cross-axis coupling, solver compliance and provisional filter tuning remain.
No force regulation, automatic gripping, slip recovery or shared autonomy is added.
