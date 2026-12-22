# M1.1 motorised axial wrist roll

The accepted M1 solver correction is isolated in commit `6822df3`. M1.1 retains
`noslip_iterations="10"`, the 2 ms timestep, contact parameters, object properties,
and the original three actuator settings. No attachments, external grasp forces
or adaptive control are used. Results below are simulations with MuJoCo 4.2.0.

## Frames and mechanical assumptions

World +z is vertical and the gripper's longitudinal/approach axis. At zero roll,
gripper +x is across the jaw opening and +y is transverse. The vertical carriage
(`stage`) translates along world +z. Its child `wrist` has its origin at the bridge
centre, world `(0, 0, 0.100 + lift)` m. Hinge `roll` rotates the entire bridge and
both jaws about local +z by the right-hand rule. Its range is [-pi, pi] radians;
this is axial spin, so a 180-degree command does not invert the object against
gravity. Positive pi/2 maps gripper +x to world +y. Each jaw still slides along
its own rotating local axis: left +x and right -x. At zero roll all collision
geometry remains in its original position. Joint positions, velocities and
controls should be addressed by name; adding the hinge changes joint indexing.

The original 0.6 kg bridge/carriage lump is split into a 0.1 kg nonrotating
carriage and a 0.5 kg rotating bridge. This is an assumed mass allocation, not a
new motor CAD model. Both portions use the original 130 x 50 x 16 mm box inertia
distribution at the original COM. The stage's explicit diagonal inertia is
`(2.29667e-5, 1.42967e-4, 1.61667e-4)` kg m^2. The bridge's inferred diagonal is
`(1.14833e-4, 7.14833e-4, 8.08333e-4)` kg m^2. Box inertia follows
`Izz = m*(width^2 + depth^2)/12`, with cyclic equivalents for the other axes.
Each jaw retains its original 0.04 kg and box geometry. Total lift mass stays
0.68 kg, or 0.83 kg with the nominal object; rotating assembly mass is 0.58 kg.
No detailed bearing or motor casing collision geometry has been invented.

Including each jaw's parallel-axis term, open-jaw roll inertia is
`8.08333e-4 + 2*(8.98667e-6 + 0.04*0.047^2) = 1.00303e-3 kg m^2`.
At the nominal grasp it is approximately 8.84e-4; the centred object adds
4.0e-5. Roll armature is explicitly 1.0e-5 kg m^2 (about 1% of assembly inertia),
rather than inheriting the prismatic default. Bearing damping is assumed to be
0.002 N m s/rad. Gravity produces no direct moment about a vertical z hinge.

## Actuation and compatibility

`roll_cmd` is an independent position actuator with unit gear, radians as input,
Kp = 0.5 N m/rad, Kv = 0.04 N m s/rad and torque limited to +/-0.01 N m.
It implements `clip(Kp*(command-angle) - Kv*angular_velocity, -0.01, 0.01)`;
joint bearing damping is additional. For inertia near 0.001 kg m^2, undamped
natural frequency is about 22 rad/s and total damping 0.042 is close to critical
(`2*sqrt(Kp*I)` is about 0.045). These are ideal servo assumptions, not a selected
hardware motor or calibrated gearbox.

For a cubic smoothstep 90-degree move over 2 s, peak speed is 1.178 rad/s and
peak acceleration 2.356 rad/s^2. Conservative inertia-plus-bearing demand is
about 0.0048 N m; 0.01 N m gives about a factor-two allowance. The extra unloaded
+180 to -180 sweep over 4 s has the same peak acceleration and twice the peak
speed, giving a conservative 0.0071 N m bound. The moderate gains intentionally
allow moving tracking lag; no feedforward or controller tuning was added.

The first three actuator indices are preserved and `roll_cmd` is appended.
`grip.mjplant.run(s, view=False, roll=0.0)` defaults to zero roll; its optional
fixed roll command is in radians. The existing 15-column baseline log format is
unchanged and selects the original actuator efforts explicitly by name.
The existing hold diagnostic writes only the first three controls, leaving roll
at its default zero. No baseline command timing was changed.

## Focused validation

Run without generating result files:

```powershell
.\.venv\Scripts\python.exe -B scripts/verify_wrist_roll.py
.\.venv\Scripts\python.exe -B scripts/verify_contact_hold.py
.\.venv\Scripts\python.exe -B -m pytest -q -p no:cacheprovider tests/test_m1.py::test_config tests/test_m1.py::test_mujoco_engine
```

The wrist diagnostic uses the nominal 0.027 m jaw command, closes during
0.5-1.2 s and lifts to 0.13 m command during 1.5-2.5 s. Cubic smoothstep rotations
run from 0 to pi/2 during 3-5 s and pi/2 to pi during 6-8 s, with hold to 10 s.
It does not apply the baseline's short external disturbance. In the unloaded
case the free object is parked on the table at x=0.2 m and the jaws remain open;
an additional pi to -pi sweep runs during 10-14 s, followed by hold to 15 s.

| Measurement | Unloaded | Nominal grasp with object |
|---|---:|---:|
| Peak motor torque (N m) | 0.005062 | 0.002957 |
| Peak moving tracking error (degrees) | 11.334, including full-range sweep | 5.655 |
| Maximum settled error at 90/180 degrees | < 1e-7 degrees | 0.0000325 degrees |
| Peak roll speed (rad/s) | 2.355 | 1.174 |
| Unexpected active contact pairs | None | None |
| MuJoCo warnings | None | None |

Unloaded stationary -180-degree tracking also passed (error < 1e-8 degrees).
At that orientation, subsequent independent jaw commands of 0.005 and 0.012 m
settled to 0.005 and 0.012 m respectively after 2 s (within 1 micrometre).
Settled metrics use 5.8-6 s and 8.8-10 s, plus 14.8-15 s for -180 degrees.
Loaded mean pad normal forces at 0/90/180 degrees were approximately
6.8157 N per jaw throughout. Tangential magnitude sums per jaw were
0.7392/0.7326 N at zero, 0.7471/0.7250 N at 90 degrees and 0.7556/0.7170 N at
180 degrees. Over the rotation/hold, pad normal minima were 6.8143 N each;
peak tangential magnitude sums were 0.7719/0.7497 N. Friction capacity at the
nominal normal force is about 8.179 N versus 1.4715 N weight. Tangential
magnitudes can include lateral contact forces and are not vertical resultants.

The object remained grasped, with minimum COM height 0.149900 m. Relative to the
wrist, maximum object axial angle error was 0.02582 degrees, lateral offset was
0.5252 micrometres, and vertical displacement over 3-10 s was +1.295 micrometres.
Maximum measured pad penetration over the whole sequence was 0.1940 mm.
Only expected object-table and object-pad contacts occurred. Collision checking
is limited to the existing model: the bridge remains collision-disabled as in
M1, and this does not validate clearance of an unmodelled motor/casing.

The zero-roll 60 s hold diagnostic still passed: mean normal forces were
13.6659/13.6660 N, tangential magnitude sums 0.8274/0.6636 N, net vertical contact
force 1.471500 N, relative drift +9.349 micrometres and mean relative velocity
+1.558e-7 m/s. The small force change from the M1 checkpoint is consistent with
the added articulated wrist and its compliant contact dynamics; mass, gains
and friction were not increased.

The independent suspended low-friction test (object mu=0.02 in memory only)
still dropped: mean normal force 13.7528 N per jaw, tangential force 0.27506 N
per jaw, capacity 0.55011 N < 1.4715 N weight, mean downward relative speed
0.30831 m/s during 0.02-0.08 s, contact loss at 0.118 s and final table-resting
height 0.024983 m. Both diagnostic assertions passed without warnings. The two
existing targeted tests passed, including the original nominal grasp/release,
deterministic repeated run and original slippery scenario failure.

## Manual viewer operation

Launch the standalone viewer, which does not overwrite actuator sliders with
the scripted baseline commands:

```powershell
.\.venv\Scripts\python.exe -B -m mujoco.viewer --mjcf assets/gripper.xml
```

In the viewer's control panel, independently set `left_cmd` and `right_cmd` to
0.027 m, let the grasp settle, then gradually raise `lift_cmd` to 0.13 m. With
the object clear of the table, gradually move `roll_cmd` to 1.570796 rad (90
degrees), then 3.141593 rad (180 degrees); negative values reverse rotation.
Use roughly 2 s per 90 degrees for the validated speed. Commands are absolute
angles within [-pi, pi], not continuous wrapping: changing +pi directly to -pi
requests a full reverse revolution. Pause/reset if a manual abrupt command loses
the object. Both jaws turn together while their two closure sliders remain
independent. The existing `grip.experiment --view` runner continuously writes
scripted commands and is not the interface for manual actuator operation.

This establishes a simulated motorised axial rotation capability under the
tested profile, not inversion, general reorientation or hardware robustness.
