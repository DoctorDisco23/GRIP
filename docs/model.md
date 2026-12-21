# M1 physical model and measurement contract

SI units, right-handed world: x along the parallel-jaw opening axis, z upward, y transverse; gravity (0,0,-9.81) m/s². Left and right joint coordinates increase inward; lift coordinate increases upward. Nominal object dimensions 40×40×50 mm, pad dimensions 14×50×56 mm, pad centers initially ±47 mm in x and 35 mm in z. Inner aperture A=0.080-qL-qR m. Each jaw moves 0–34 mm; lift 0–160 mm. Geometric first contact at symmetric q=20 mm. Object starts on the support at z=25 mm, with a free six-DOF rigid body in MJCF. Stage mass 0.6 kg, jaw mass 0.04 kg each. Friction and object mass are scenario inputs to the plant, not controller observations.

## Full model

Generalized rigid-body dynamics: M(q) q̈ + C(q,q̇) + g(q) = Sᵀu + J_cᵀλ + J_dᵀw. Contact consists of unilateral compression N≥0, separating nonpenetration in the ideal rigid limit, and Coulomb cone ||T||≤μN. In MuJoCo the compliant constraint solver permits small penetration; `solref` / `solimp` set numerical constraint response, not a calibrated material modulus. Each pad can generate multiple contact points; reported normal force is the sum of contact normals, tangential channel sums magnitudes (not vector resultant). Object priority enforces its friction coefficient at contacting pairs, including table; this changes support friction as well. No adhesion or welded grasp. No separate object compliance model or calibrated physical damage.

Position servos: u_i=clip(Kp(q_i*−q_i)−Kv q̇_i,−u_max,+u_max), with jaw Kp=1000 N/m, Kv=12 N·s/m, max 30 N; lift Kp=1500 N/m, Kv=60 N·s/m, max 100 N. Joint damping additional. Idealized servo; no motor current loop, gears, backlash or communication delay. Static vertical retention requires μ(N_L+N_R)≥mg+downward load; during upward acceleration add ma_z. It is necessary, not sufficient for 3D stability: torque balance and contact geometry matter. External downward disturbance is applied at the object COM during 2.8–3.1 s.

## Reduced diagnostic (implemented and run)

Symmetric jaws q; lateral object motion and rotation removed. Stage h and object z evolve dynamically. State (q,q̇,h,ḣ,z,ż). While pad overlap exists and q>0.020, N=max(0,k(q−0.020)+25q̇); otherwise N=0. k=18,000 N/m is an assumed penalty stiffness, not a measured object property. T=μN tanh((ḣ−ż)/0.002) per jaw, a regularized friction model, permitting small creep even when a real contact would stick. Ground reaction G=max(0,20000(0.025−z)−50ż) when penetrated, otherwise zero. Soft end stops of 30 kN/m supplement servo saturation (not exact hard joint constraints).

0.042 q̈=u_j−N−2q̇+stop_q; 0.68 ḧ=u_h−0.68g−2T−5ḣ+stop_h; m z̈=2T+G−mg+w_z. The contact-overlap gate abs(z−(0.035+h))<0.053 is discontinuous: a re-entering object can produce an artificial normal impulse. This is a diagnostic reduced model, not an equivalence proof for the full engine. LSODA integrates at rtol 2e−6, atol 1e−8, max step 2 ms, output 5 ms. Full model timestep 2 ms. Fixed initial state; no randomness in M1.

## Observations versus privileged state

| Signal | Available in real system? | Current use |
|---|---|---|
| Operator aperture/lift command | Yes | B0 input |
| Joint position/velocity | Encoder, velocity derived | Inner position servo |
| Actuator effort | Potential current-based proxy after calibration | Evaluator logging only |
| True normal/tangent contacts | No; future calibrated tactile/force sensors or observer | Simulator-only evaluation |
| Object position, relative motion, mass, friction, stiffness | Not directly; vision/force may provide noisy estimates | Simulator-only evaluation / plant parameters |

Future measurement model y_k=h(x_k,u_k)+v_k, with timestamped sampling, quantization, delay, dropout and sensor noise calibrated separately. No true μ/m/k, exact object pose, contact solver wrench or penetration supplied to evaluated controllers unless an explicitly labelled oracle sensitivity study. Estimation: sticking gives only lower bound μ≥||T||/N, not unique friction; slip/excitation with known force may constrain μ. Mass requires known vertical wrench and acceleration (or quasi-static unsupported lift), excluding unknown support/disturbance. Stiffness requires measurable deflection and force, separating actuator, pad and object compliance. Joint current alone generally cannot separate these. M3 must assess observability and conditioning, not presume identifiability.

Gesture map: ratio of image-plane thumb-index distance to wrist-middle MCP distance, with aspect-corrected pixels. User calibrates closed/open ratios; saturate, exponential filter (τ=0.12 s), hold through brief tracking loss then open after 0.5 s. This policy is simulation-only (dropping real objects may be unsafe); eventual hardware needs task-specific safe state. No force, reliable metric depth, or calibrated 3D pose inferred from pinch geometry. Webcam integration remains unverified and deferred.
