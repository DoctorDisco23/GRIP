"""Focused M1.1 mechanics check; prints JSON without writing result files."""
from pathlib import Path
import json

import mujoco as mj
import numpy as np

ASSET = Path(__file__).resolve().parents[1] / 'assets' / 'gripper.xml'


def smooth(t, start, duration):
    u = np.clip((t-start)/duration, 0, 1)
    return u*u*(3-2*u)


def run(loaded):
    model = mj.MjModel.from_xml_path(str(ASSET))
    data = mj.MjData(model)
    oid = model.body('object').id
    wrist = model.body('wrist').id
    objq = model.joint('object_free').qposadr[0]
    rq = model.joint('roll').qposadr[0]
    rv = model.joint('roll').dofadr[0]
    rollact = model.actuator('roll_cmd').id
    pads = [model.geom(n).id for n in ('left_pad', 'right_pad')]
    og = model.geom('object_geom').id
    table = model.geom('table').id
    if not loaded:
        data.qpos[objq] = .2  # Park the free object on the table, outside jaw reach.
    rows = []; unexpected = set(); min_dist = 0.0
    duration = 10 if loaded else 15
    for i in range(round(duration/model.opt.timestep)+1):
        t = i*model.opt.timestep
        angle = np.pi/2*(smooth(t, 3, 2)+smooth(t, 6, 2))
        if not loaded:
            angle -= 2*np.pi*smooth(t, 10, 4)
        closure = .027*np.clip((t-.5)/.7, 0, 1) if loaded else 0.0
        lift = .13*np.clip(t-1.5, 0, 1)
        data.ctrl[:] = [closure, closure, lift, angle]
        mj.mj_forward(model, data)
        normal = np.zeros(2); tangent = np.zeros(2)
        for j in range(data.ncon):
            c = data.contact[j]
            pair = {int(c.geom1), int(c.geom2)}
            f = np.zeros(6); mj.mj_contactForce(model, data, j, f)
            for k, p in enumerate(pads):
                if pair == {p, og}:
                    normal[k] += f[0]; tangent[k] += np.linalg.norm(f[1:3])
                    min_dist = min(min_dist, float(c.dist))
            if pair not in ({og, table}, {pads[0], og}, {pads[1], og}) and f[0] > 1e-6:
                unexpected.add(tuple(sorted(model.geom(g).name for g in pair)))
        # Object pose expressed in the rotating wrist frame, with no feedback use.
        R = data.xmat[wrist].reshape(3, 3)
        relative = R.T @ (data.xpos[oid]-data.xpos[wrist])
        object_R = R.T @ data.xmat[oid].reshape(3, 3)
        object_angle = np.arctan2(object_R[1, 0], object_R[0, 0])
        rows.append([t, angle, data.qpos[rq], data.qvel[rv], data.actuator_force[rollact],
                     data.xpos[oid, 2], *normal, *tangent, *relative, object_angle])
        if i < round(duration/model.opt.timestep):
            mj.mj_step(model, data)
    a = np.array(rows)
    print(json.dumps(dict(case='loaded' if loaded else 'unloaded', version=mj.__version__,
        peak_torque_Nm=float(abs(a[:, 4]).max()),
        peak_tracking_error_deg=float(np.rad2deg(abs(a[a[:, 0] >= 3, 1]-a[a[:, 0] >= 3, 2])).max()),
        peak_roll_speed_rad_s=float(abs(a[:, 3]).max()),
        min_contact_distance_m=min_dist, unexpected_contact_pairs=sorted(unexpected),
        warnings=data.warning.number.tolist())))
    for start, end, name in [(2.8, 3, 'zero'), (5.8, 6, '90deg'), (8.8, 10, '180deg')] + ([] if loaded else [(14.8, 15, 'minus180deg')]):
        w = a[(a[:, 0] >= start) & (a[:, 0] <= end)]
        print(json.dumps(dict(case='loaded' if loaded else 'unloaded', plateau=name,
            actual_angle_deg=float(np.rad2deg(w[:, 2].mean())),
            max_tracking_error_deg=float(np.rad2deg(abs(w[:, 1]-w[:, 2])).max()),
            normal_mean_N=w[:, 6:8].mean(axis=0).tolist(), tangent_mean_N=w[:, 8:10].mean(axis=0).tolist(),
            max_object_relative_angle_deg=float(np.rad2deg(abs(w[:, 13])).max()) if loaded else None)))
        assert max(abs(w[:, 1]-w[:, 2])) < np.deg2rad(.1), name
    assert np.isfinite(a).all() and not data.warning.number.any()
    assert not unexpected
    assert abs(a[:, 4]).max() <= .010000001
    # Check both joints and actuator limits, including the negative unloaded endpoint.
    assert a[:, 2].min() >= -np.pi-.001 and a[:, 2].max() <= np.pi+.001
    if loaded:
        hold = a[a[:, 0] >= 3]
        print(json.dumps(dict(case='loaded_retention', min_object_z_m=float(hold[:, 5].min()),
            normal_min_N=hold[:, 6:8].min(axis=0).tolist(), normal_peak_N=hold[:, 6:8].max(axis=0).tolist(),
            tangent_peak_N=hold[:, 8:10].max(axis=0).tolist(),
            relative_z_change_m=float(hold[-1, 12]-hold[0, 12]),
            max_relative_xy_m=float(np.linalg.norm(hold[:, 10:12], axis=1).max()),
            max_object_relative_angle_deg=float(np.rad2deg(abs(hold[:, 13])).max()))))
        assert hold[:, 5].min() > .125 and hold[:, 6:8].min() > 0
        assert abs(hold[:, 13]).max() < np.deg2rad(1)
        assert abs(hold[-1, 12]-hold[0, 12]) < .001
    else:
        # Exercise independent jaw motion with the complete wrist already rotated.
        data.ctrl[:2] = [.005, .012]
        for _ in range(round(2/model.opt.timestep)):
            mj.mj_step(model, data)
        actual = [float(data.qpos[model.joint(n).qposadr[0]])
                  for n in ('left_slide', 'right_slide')]
        print(json.dumps(dict(case='independent_jaws_at_minus180deg',
                              commands_m=[.005, .012], actual_m=actual)))
        np.testing.assert_allclose(actual, [.005, .012], atol=1e-6, rtol=0)
        assert not data.warning.number.any()


if __name__ == '__main__':
    run(False)
    run(True)
