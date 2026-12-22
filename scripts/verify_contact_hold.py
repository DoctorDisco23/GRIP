"""Focused M1 diagnostic; prints measurements and never writes result files.

Run from the repository root: .venv/Scripts/python.exe -B scripts/verify_contact_hold.py
"""
from pathlib import Path
import json
import time
import statistics

import mujoco as mj
import numpy as np

ASSET = Path(__file__).resolve().parents[1] / 'assets' / 'gripper.xml'


def measure(model, data):
    mj.mj_forward(model, data)
    og = model.geom('object_geom').id
    normal = np.zeros(2)
    tangent = np.zeros(2)
    vertical = 0.0
    friction = []
    for j in range(data.ncon):
        c = data.contact[j]
        for k, name in enumerate(('left_pad', 'right_pad')):
            if {int(c.geom1), int(c.geom2)} == {og, model.geom(name).id}:
                f = np.zeros(6)
                mj.mj_contactForce(model, data, j, f)
                normal[k] += f[0]
                tangent[k] += np.linalg.norm(f[1:3])
                vertical += (1 if c.geom2 == og else -1) * (c.frame.reshape(3, 3).T @ f[:3])[2]
                friction.append(float(c.friction[0]))
    lift = model.joint('lift')
    obj = model.joint('object_free')
    z = data.xpos[model.body('object').id, 2]
    return np.array([data.time, z, z-.035-data.qpos[lift.qposadr[0]],
                     data.qvel[obj.dofadr[0]+2]-data.qvel[lift.dofadr[0]],
                     *normal, *tangent, vertical]), friction


def main():
    model = mj.MjModel.from_xml_path(str(ASSET))
    assert model.opt.noslip_iterations == 10
    data = mj.MjData(model)
    dt = model.opt.timestep
    # Same open-loop commands as the diagnosis; no object feedback or disturbance.
    for i in range(round(3/dt)):
        t = i*dt
        data.ctrl[:3] = [.034*np.clip((t-.5)/.7, 0, 1)]*2 + [.0952*np.clip(t-1.5, 0, 1)]
        mj.mj_step(model, data)
    data.ctrl[:3] = [.034, .034, .0952]
    seed_q, seed_v = data.qpos.copy(), data.qvel.copy()
    rows = []
    start = time.perf_counter()
    for i in range(round(60/dt)+1):
        row, friction = measure(model, data)
        rows.append(row)
        if i < round(60/dt):
            mj.mj_step(model, data)
    hold_wall = time.perf_counter()-start
    a = np.array(rows)
    assert np.isfinite(a).all()
    assert a[:, 1].min() > .1 and a[:, 4:6].min() > 10
    assert abs(a[-1, 2]-a[0, 2]) < .0001
    assert np.max(np.abs(a[:, 3])) < 1e-5
    assert not data.warning.number.any()
    print(json.dumps(dict(case='corrected_60s_hold', version=mj.__version__,
        normal_mean_N=a[:, 4:6].mean(axis=0).tolist(), tangent_mean_N=a[:, 6:8].mean(axis=0).tolist(),
        vertical_contact_mean_N=float(a[:, 8].mean()), effective_mu=sorted(set(friction)),
        relative_velocity_mean_m_s=float(a[:, 3].mean()), relative_velocity_max_abs_m_s=float(abs(a[:, 3]).max()),
        relative_displacement_m=float(a[-1, 2]-a[0, 2]), min_object_z_m=float(a[:, 1].min()),
        wall_seconds_including_measurement=hold_wall, warnings=data.warning.number.tolist())))

    # Independent low-friction model initialized at the freely suspended hold pose.
    # Initialization is explicit, not a force, attachment, or runtime constraint.
    low = mj.MjModel.from_xml_path(str(ASSET))
    low.geom_friction[low.geom('object_geom').id, 0] = .02
    d = mj.MjData(low)
    d.qpos[:] = seed_q
    d.qvel[:] = seed_v
    d.ctrl[:3] = [.034, .034, .0952]
    initial, mu = measure(low, d)
    rows = []; lost = None
    for i in range(round(2/dt)+1):
        row, _ = measure(low, d); rows.append(row)
        if lost is None and row[4:6].sum() < .01:
            lost = float(d.time)
        if i < round(2/dt):
            mj.mj_step(low, d)
    b = np.array(rows)
    # Analyze sliding before loss of contact, away from the initialization transient.
    sliding = b[(b[:, 0] >= .02) & (b[:, 0] <= .08)]
    capacity = .02*sliding[:, 4:6].sum(axis=1)
    assert max(capacity) < .15*9.81
    assert sliding[:, 3].mean() < -.01 and lost is not None
    assert b[-1, 1] < .03 and not d.warning.number.any()
    print(json.dumps(dict(case='infeasible_mu_0.02_from_suspended_pose', effective_mu=sorted(set(mu)),
        initial_object_z_m=float(initial[1]), sliding_window_s=[.02, .08],
        normal_mean_N=sliding[:, 4:6].mean(axis=0).tolist(), tangent_mean_N=sliding[:, 6:8].mean(axis=0).tolist(),
        capacity_mean_N=float(capacity.mean()), weight_N=.15*9.81,
        relative_velocity_mean_m_s=float(sliding[:, 3].mean()),
        relative_velocity_min_m_s=float(b[:, 3].min()), contact_lost_s=lost,
        final_object_z_m=float(b[-1, 1]), warnings=d.warning.number.tolist())))

    # Paired solver-only timings at a common contact-rich starting state.
    # Reset each trial so the baseline cannot become cheaper by dropping the object.
    timings = {0: [], 10: []}
    for repeat in range(3):
        for ns in ((0, 10) if repeat % 2 == 0 else (10, 0)):
            model.opt.noslip_iterations = ns
            d = mj.MjData(model); d.qpos[:] = seed_q; d.qvel[:] = seed_v
            d.ctrl[:3] = [.034, .034, .0952]
            start = time.perf_counter()
            for _ in range(round(10/dt)):
                mj.mj_step(model, d)
            timings[ns].append(time.perf_counter()-start)
    base, corrected = (statistics.median(timings[n]) for n in (0, 10))
    print(json.dumps(dict(case='paired_10s_step_only_timing', repeats=3, wall_seconds=timings,
        median_baseline_s=base, median_corrected_s=corrected,
        overhead_percent=100*(corrected/base-1), corrected_simulated_seconds_per_wall_second=10/corrected)))


if __name__ == '__main__':
    main()
