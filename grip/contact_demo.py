"""Deterministic H5.1 headless measurement demonstration; prints JSON, writes no files.

Run: python -B -m grip.contact_demo
"""
import json

import mujoco as mj
import numpy as np

from .conditioning import DEFAULT_LIFT, DEFAULT_ROLL
from .intent import Command
from .teleop import SimBridge, TELEOP_PINCH


def object_balance(bridge):
    """Separate external contacts from grasp; current free-body COM equals origin."""
    m, d = bridge.model, bridge.data
    sensor = bridge.grasp_sensor
    external = np.zeros(3)
    external_count = 0
    for index in range(d.ncon):
        c = d.contact[index]
        if sensor.object_geom not in (c.geom1, c.geom2) or sensor.classify(int(c.geom1), int(c.geom2)):
            continue
        if c.efc_address < 0:
            continue
        wrench = np.zeros(6)
        mj.mj_contactForce(m, d, index, wrench)
        external += (1 if c.geom2 == sensor.object_geom else -1)*c.frame.reshape(3, 3).T @ wrench[:3]
        external_count += 1
    oid = m.body('object').id
    dof = m.joint('object_free').dofadr[0]
    acceleration = d.qacc[dof:dof+3].copy()
    gravity = m.body_mass[oid]*m.opt.gravity
    grasp = np.array(bridge.grasp_summary['force_world_N'])
    # No applied disturbances in this demonstration. Gravity and external
    # contacts are included rather than assuming mg is carried by pad friction.
    residual = grasp+external+gravity-m.body_mass[oid]*acceleration
    return dict(grasp_force_world_N=grasp.tolist(), external_force_world_N=external.tolist(),
                external_contact_count=external_count, acceleration_world_m_s2=acceleration.tolist(),
                balance_residual_N=residual.tolist())


def run():
    b = SimBridge((TELEOP_PINCH, DEFAULT_LIFT, DEFAULT_ROLL))
    b.arm(0)
    windows = [('no_contact', .3, .5), ('bilateral', 2.8, 3.3), ('compression', 4.6, 5),
               ('lifted', 7.5, 8), ('rotated', 10.5, 11), ('released', 14, 14.5)]
    records = {name: [] for name, _, _ in windows}
    first = None
    for i in range(7500):
        t = i*b.model.opt.timestep
        jaw = 0 if t < .5 or t >= 11 else (.027 if t < 3.5 else .034)
        lift = .0952 if t >= 5 else 0
        roll = np.pi/2 if t >= 8 else 0
        if i % 15 == 0:
            assert b.submit(t, Command(True, 'Synthetic diagnostic command', jaw, jaw, lift, roll), t)
        b.step(t)
        if b._sense_steps % 5:
            continue
        summary = b.grasp_summary
        if first is None and (summary['left']['contact'] or summary['right']['contact']):
            first = dict(phase='initial_contact', **summary)
        for name, start, end in windows:
            if start <= summary['solution_time_s'] < end:
                balance = object_balance(b)
                records[name].append(dict(summary=summary, balance=balance,
                    z=float(b.data.xpos[b.model.body('object').id, 2]), roll=float(b.data.qpos[b.qids[3]])))
    results = []
    def maximum(rows, side, field):
        return max((r['summary'][side][field] for r in rows
                    if r['summary'][side][field] is not None), default=None)
    for name, _, _ in windows:
        rows = records[name]
        entry = dict(phase=name, samples=len(rows),
            normal_N=[float(np.mean([r['summary'][s]['normal_N'] for r in rows])) for s in ('left', 'right')],
            tangent_N=[float(np.mean([r['summary'][s]['tangent_N'] for r in rows])) for s in ('left', 'right')],
            utilization_max=[maximum(rows, s, 'utilization_max') for s in ('left', 'right')],
            tangent_speed_max_m_s=[maximum(rows, s, 'tangent_speed_max_m_s') for s in ('left', 'right')],
            counts=[rows[-1]['summary'][s]['count'] for s in ('left', 'right')], bilateral=rows[-1]['summary']['bilateral'],
            object_z_min_m=min(r['z'] for r in rows), roll_rad=rows[-1]['roll'],
            grasp_force_world_N=np.mean([r['balance']['grasp_force_world_N'] for r in rows], axis=0).tolist(),
            external_force_world_N=np.mean([r['balance']['external_force_world_N'] for r in rows], axis=0).tolist(),
            max_acceleration_m_s2=max(np.linalg.norm(r['balance']['acceleration_world_m_s2']) for r in rows),
            max_balance_residual_N=max(np.linalg.norm(r['balance']['balance_residual_N']) for r in rows))
        results.append(entry)
    assert first is not None
    assert results[0]['normal_N'] == [0, 0] and results[-1]['normal_N'] == [0, 0]
    assert results[1]['bilateral'] and min(results[2]['normal_N']) > max(results[1]['normal_N'])
    assert results[3]['object_z_min_m'] > .1 and results[4]['object_z_min_m'] > .1
    assert results[-1]['object_z_min_m'] < .03
    assert max(r['max_balance_residual_N'] for r in results) < 1e-5
    assert not b.data.warning.number.any()
    return first, results


if __name__ == '__main__':
    first, results = run()
    print(json.dumps(first))
    for row in results:
        print(json.dumps(row))
