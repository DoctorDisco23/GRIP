# M1 contact-solver correction

Verified with MuJoCo 4.2.0. The XML now enables `noslip_iterations="10"`
to suppress soft tangential-constraint creep. All physical parameters, actuator
settings and controller code are unchanged. This is a numerical modelling
decision, not a calibrated material property or hardware validation. NoSlip adds
solver cost and can affect inverse-dynamics consistency; it does not attach the
object or remove the Coulomb friction limit.

Reproduce from the repository root without generating result files:

```powershell
.\.venv\Scripts\python.exe -B scripts/verify_contact_hold.py
```

The diagnostic starts from the XML initial state, ramps jaw commands from zero to
0.034 m during 0.5–1.2 s and lift from zero to 0.0952 m during 1.5–2.5 s, then
holds those commands from 3–63 s without disturbance. Object motion remains free.
Contact forces are measured with `mj_contactForce`; each pad's normal forces and
tangential magnitudes are summed. Relative velocity is object COM vertical
velocity minus lift velocity.

| Measured quantity | Corrected 60 s hold | Infeasible low-friction drop |
|---|---:|---:|
| Effective sliding friction | 0.6 | 0.02 |
| Mean normal force L/R (N) | 13.67766 / 13.67773 | 13.76574 / 13.76574 |
| Mean tangential magnitude L/R (N) | 0.80636 / 0.67743 | 0.27531 / 0.27531 |
| Mean relative vertical velocity (m/s) | +1.1513e-7 | -0.30814 |
| Outcome | Retained throughout | Lost pad contact at 0.118 s; landed on table |

Hold drift was +6.9077 micrometres over 60 s; maximum absolute relative velocity
was 1.4972e-7 m/s. Minimum object COM height was 0.115100 m. Mean net vertical pad
force was 1.471500 N, matching weight. Tangential magnitudes need not sum to the
vertical resultant because individual contacts can also carry lateral forces.
Both runs produced no MuJoCo warnings and passed the diagnostic assertions.
The previously measured uncorrected stationary slip was -1.03835 mm/s.

For an actual drop test, the independent low-friction model is initialized at the
freely suspended pose and velocity reached at 3 s in the nominal run. Only its
object sliding friction is set to 0.02 in memory; the XML retains 0.6. Commands,
mass, force limits and remaining parameters are identical. Measurements in the
table use 0.02–0.08 s after initialization, before contact loss. Available capacity
is `0.02*(N_L+N_R) = 0.55063 N < mg = 1.4715 N`; tangential forces reach that limit.
Peak downward relative speed was 1.21852 m/s; final COM height at 2 s was
0.024983 m. This is an initialized suspended-grasp failure test, not a claim that
the low-friction object could first be lifted from the table.

Runtime comparison used three paired 10 s step-only trials per setting, each
reset to the same contact-rich suspended state; execution order alternated.
Median wall time was 0.14036 s with NoSlip disabled and 0.17687 s with 10
iterations: 26.0% overhead, approximately 56.5 simulated seconds per wall second
for the corrected setting on this machine. This excludes force instrumentation;
the fully instrumented 60 s hold took 17.80 s. Timing is machine/load dependent.

Scope: focused M1 verification only; no M2 work or hardware claims.
