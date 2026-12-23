"""H5.3 matched native-physics comparisons; object state is evaluator-only.

python -B -m grip.adaptive_demo [--scenario recovery|abrupt|excess|infeasible] [--characterize]
"""
import argparse
import json
import math

import mujoco as mj
import numpy as np

from .adaptive import ForceSettings, pad_load
from .conditioning import DEFAULT_LIFT, DEFAULT_ROLL
from .contact import GraspSensor
from .intent import Command
from .mjplant import ASSET
from .teleop import SimBridge, TELEOP_PINCH


def characterize():
    m = mj.MjModel.from_xml_path(str(ASSET)); d = mj.MjData(m)
    sensor = GraspSensor(m)
    ids = [m.actuator(n+'_cmd').id for n in ('left', 'right', 'lift', 'roll')]
    for i in range(750):
        t = i*.002
        q = .027*np.clip((t-.2)/.8, 0, 1)
        d.ctrl[ids] = [q, q, 0, 0]; mj.mj_step(m, d)
    rows = []
    for q in (.0268, .027, .0272, .027):
        forces = []
        for i in range(250):
            t = d.time
            d.ctrl[ids] = [q, q, 0, 0]; mj.mj_step(m, d)
            if i >= 150 and i % 5 == 0:
                s = sensor.read(d, t).summary()
                forces.append([s['left']['normal_N'], s['right']['normal_N']])
        rows.append(dict(jaw_target_m=q, force_N=np.mean(forces, axis=0).tolist()))
    return dict(plateaus=rows, slope_N_m=((np.array(rows[2]['force_N'])-rows[0]['force_N'])/.0004).tolist())


def trial(mode, scenario='recovery'):
    settings = ForceSettings(max_normal_N=4) if scenario == 'infeasible' else ForceSettings()
    initial_mode = 'position' if scenario == 'excess' else mode
    b = SimBridge((TELEOP_PINCH, DEFAULT_LIFT, DEFAULT_ROLL), grasp_mode=initial_mode, force_settings=settings)
    b.arm(0)
    release_time, end = 14.5, 17.0
    oid, wid = b.model.body('object').id, b.model.body('wrist').id
    og = b.grasp_sensor.object_geom
    pads = list(b.grasp_sensor.pads)
    records = []
    hold_reference = None
    hold_change = 0.0
    mode_jump = 0.0
    changed_mu = False
    previous_z = previous_t = None
    original_rel = None
    truth_since = slip_onset = recover_since = recovered_at = None
    for i in range(round(end/.002)):
        t = i*.002
        if scenario == 'excess' and i == 1500 and mode == 'adaptive':
            before = b.reference.copy(); b.set_grasp_mode('adaptive')
            mode_jump = float(np.max(abs(b.reference-before)))
        if t >= 11.5 and scenario in ('recovery', 'abrupt', 'infeasible') and not changed_mu:
            # Predetermined physical disturbance, identical in each pair. Never
            # passed to the controller; it sees only actual contact parameters.
            b.model.geom_friction[og, 0] = .31 if scenario == 'recovery' else .25 if scenario == 'abrupt' else .15
            changed_mu = True
        if i == 4400:
            b.disarm('Synthetic tracking interruption')
            hold_reference = b.reference.copy()
        if i == 4700:
            b.arm(t)  # Same measured-state re-arm path as live operation.
        holding = 8.8 <= t < 9.4
        jaw = (0 if t < .5 or t >= release_time else .034 if scenario == 'excess' else .027)
        lift = .0952 if t >= 4 else 0
        roll = np.pi/2 if t >= 7 else 0
        if i % 15 == 0 and not holding:
            assert b.submit(t, Command(True, 'Matched synthetic intent', jaw, jaw, lift, roll), t)
        b.step(t)
        if holding:
            hold_change = max(hold_change, float(np.max(abs(b.reference-hold_reference))))
        if b._sense_steps % 5:
            continue
        s, fc = b.grasp_summary, b.force_control.snapshot()
        relative_z = float(b.data.xpos[oid, 2]-b.data.xpos[wid, 2])
        velocity = (relative_z-previous_z)/(s['solution_time_s']-previous_t) if previous_t is not None else 0
        previous_z, previous_t = relative_z, s['solution_time_s']
        top = b.data.geom_xpos[og, 2]+np.dot(abs(b.data.geom_xmat[og].reshape(3, 3)[2]), b.model.geom_size[og])
        bottom = min(b.data.geom_xpos[g, 2]-np.dot(abs(b.data.geom_xmat[g].reshape(3, 3)[2]), b.model.geom_size[g]) for g in pads)
        separated = bool(top < bottom-.0001)
        if 11.3 <= t < 11.5 and original_rel is None:
            original_rel = relative_z
        if 11.5 <= t < release_time:
            if velocity < -.002:
                truth_since = s['solution_time_s'] if truth_since is None else truth_since
                if slip_onset is None and s['solution_time_s']-truth_since >= .03:
                    slip_onset = truth_since
            else:
                truth_since = None
            if slip_onset is not None and abs(velocity) < .0005 and not separated:
                recover_since = s['solution_time_s'] if recover_since is None else recover_since
                if recovered_at is None and s['solution_time_s']-recover_since >= .2:
                    recovered_at = recover_since
            else:
                recover_since = None
        normals = [s[side]['normal_N'] for side in ('left', 'right')]
        records.append(dict(t=t, normals=normals, relative_z=relative_z, separated=separated,
                            z=float(b.data.xpos[oid, 2]), state=fc['state'], goal=fc['target_N'],
                            jaw_reference=float(max(b.reference[:2])),
                            saturated=fc['saturated'], intervention=fc['intervention'], warning=fc['warning']))
    eval_start = 3 if scenario == 'excess' else 6.5
    active = [r for r in records if eval_start <= r['t'] < release_time]
    steady = [r for r in records if 6.5 <= r['t'] < 7]
    late = [r for r in records if 13.5 <= r['t'] < 14.5]
    post = [r for r in records if 11.5 <= r['t'] < release_time]
    inherited = [r for r in records if 3 <= r['t'] < 4] if scenario == 'excess' else []
    tracking = [(np.mean(r['normals'])-r['goal'])**2 for r in active if r['goal'] is not None and r['state'] in ('REGULATING', 'LIMITED')]
    steady_goal = settings.retention_floor_N  # No mass/truth used to construct the sensed-force floor.
    normals_all = np.array([r['normals'] for r in records if r['t'] < release_time])
    result = dict(scenario=scenario, mode=mode, evaluation_window_s=[eval_start, release_time],
        retained=not any(r['separated'] for r in records if 6.5 <= r['t'] < release_time),
        mean_normal_N=np.mean([r['normals'] for r in active], axis=0).tolist(), peak_normal_N=normals_all.max(axis=0).tolist(),
        steady_normal_N=np.mean([r['normals'] for r in steady], axis=0).tolist(),
        steady_force_p2p_N=np.ptp([r['normals'] for r in steady], axis=0).tolist(),
        late_force_p2p_N=np.ptp([r['normals'] for r in late], axis=0).tolist(),
        steady_floor_RMSE_N=float(np.sqrt(np.mean([(np.mean(r['normals'])-steady_goal)**2 for r in steady]))),
        adaptive_force_RMSE_N=math.sqrt(float(np.mean(tracking))) if tracking else None,
        slip_displacement_m=max(0, max(original_rel-r['relative_z'] for r in post)),
        slip_onset_s=slip_onset, recovered_s=recovered_at,
        recovery_latency_s=recovered_at-slip_onset if recovered_at is not None and slip_onset is not None else None,
        saturation_s=.01*sum(r['saturated'] for r in active), intervention_s=.01*sum(r['intervention'] for r in active),
        force_limit_N=settings.max_normal_N,
        samples_over_limit=sum(max(r['normals']) > settings.max_normal_N+1e-6 for r in records if r['t'] < release_time),
        active_samples_over_limit=sum(max(r['normals']) > settings.max_normal_N+1e-6 for r in active),
        inherited_over_limit_s=.01*sum(max(r['normals']) > settings.max_normal_N+1e-6 for r in inherited),
        hold_reference_change_m=hold_change, mode_switch_reference_jump=mode_jump,
        warning_seen=any(bool(r['warning']) for r in active), released_object_z_m=records[-1]['z'],
        max_jaw_target_m=max(r['jaw_reference'] for r in records), warnings=b.data.warning.number.tolist())
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scenario', choices=('recovery', 'abrupt', 'excess', 'infeasible'))
    parser.add_argument('--characterize', action='store_true')
    args = parser.parse_args()
    if args.characterize:
        print(json.dumps(characterize()))
    for scenario in ([args.scenario] if args.scenario else ('recovery', 'abrupt', 'excess', 'infeasible')):
        for mode in ('position', 'adaptive'):
            print(json.dumps(trial(mode, scenario)), flush=True)
