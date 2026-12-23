"""H5.2 deterministic native-physics trials; no geometry changes or qpos tracking.

The independent evaluator uses object/body poses, not estimator/contact speeds.
Run: python -B -m grip.stability_demo
"""
import json

import mujoco as mj
import numpy as np

from .contact import GraspSensor
from .mjplant import ASSET
from .stability import GraspEstimator


def trial(release=False):
    m = mj.MjModel.from_xml_path(str(ASSET))
    d = mj.MjData(m)
    sensor, estimator = GraspSensor(m), GraspEstimator()
    ids = [m.actuator(n+'_cmd').id for n in ('left', 'right', 'lift', 'roll')]
    if release:
        times = [0, .5, 2.5, 3, 5, 6, 8, 9, 11.2, 12]
        left = right = [0, 0, .027, .027, .027, .027, .027, .027, 0, 0]
        lift = [0, 0, 0, 0, .0952, .0952, .0952, .0952, .0952, .0952]
        roll = [0, 0, 0, 0, 0, 0, np.pi/2, np.pi/2, np.pi/2, np.pi/2]
        evaluation_start = 8.5
    else:
        times = [0, 1, 2.3, 3, 4.5, 5.5, 7.5, 8.5, 10.5, 11.5, 16.5, 19.5]
        left = [0, 0, .024, .024, .027, .027, .027, .027, .027, .027, .0202, .0202]
        right = [0, 0, 0, 0, .027, .027, .027, .027, .027, .027, .0202, .0202]
        lift = [0, 0, 0, 0, 0, 0, .0952, .0952, .0952, .0952, .0952, .0952]
        roll = [0, 0, 0, 0, 0, 0, 0, 0, np.pi/2, np.pi/2, np.pi/2, np.pi/2]
        evaluation_start = 11
    oid, wid = m.body('object').id, m.body('wrist').id
    og = sensor.object_geom
    padids = list(sensor.pads)
    rows, events = [], []
    held_poses, normal_reserves = [], []
    pose_baseline = None
    previous_z = previous_t = None
    truth_since = truth_slip = truth_loss = None
    observed_slip = observed_loss = None
    original_relative_z = None
    last_event = 0
    for i in range(round(times[-1]/m.opt.timestep)):
        t = float(d.time)
        controls = [np.interp(t, times, signal) for signal in (left, right, lift, roll)]
        d.ctrl[ids] = controls
        mj.mj_step(m, d)
        if (i+1) % 5:
            continue
        measurement = sensor.read(d, t)
        # Release trial supplies the actual scripted operator-open request at 9 s,
        # ahead of the finite-slew actuator reference, just like raw webcam intent.
        operator_jaw = 0 if release and t >= 9 else float(np.mean(controls[:2]))
        estimate = estimator.update(measurement, operator_jaw, controls[3])
        if estimate['event_id'] != last_event:
            events.append(estimate['last_event'])
            last_event = estimate['event_id']
        relative_z = float(d.xpos[oid, 2]-d.xpos[wid, 2])
        normal_start, normal_end = (5.5, 9) if release else (7.8, 11.5)
        if normal_start <= t < normal_end:
            rw = d.xmat[wid].reshape(3, 3)
            relative_position = rw.T @ (d.xpos[oid]-d.xpos[wid])
            relative_rotation = rw.T @ d.xmat[oid].reshape(3, 3)
            if pose_baseline is None:
                pose_baseline = (relative_position.copy(), relative_rotation.copy())
            angle = np.arccos(np.clip((np.trace(relative_rotation @ pose_baseline[1].T)-1)/2, -1, 1))
            held_poses.append((float(np.linalg.norm(relative_position-pose_baseline[0])), float(angle)))
            normal_reserves.append(estimate['reserve_fraction'])
        velocity = (relative_z-previous_z)/(t-previous_t) if previous_t is not None else 0
        previous_z, previous_t = relative_z, t
        # Independent retention truth: compare world geometry extents, not force flags.
        object_top = d.geom_xpos[og, 2]+np.dot(abs(d.geom_xmat[og].reshape(3, 3)[2]), m.geom_size[og])
        pad_bottom = min(d.geom_xpos[g, 2]-np.dot(abs(d.geom_xmat[g].reshape(3, 3)[2]), m.geom_size[g]) for g in padids)
        if t >= evaluation_start:
            if original_relative_z is None:
                original_relative_z = relative_z
            if velocity < -.002 and relative_z < original_relative_z:
                truth_since = t if truth_since is None else truth_since
                if truth_slip is None and t-truth_since >= .03:
                    truth_slip = truth_since
            else:
                truth_since = None
            if truth_loss is None and object_top < pad_bottom-.0001:
                truth_loss = t
            if observed_slip is None and estimate['state'] == 'SUSPECTED_SLIP':
                observed_slip = t
            if observed_loss is None and estimate['state'] == 'LOST':
                observed_loss = t
        rows.append(dict(t=t, state=estimate['state'], z=float(d.xpos[oid, 2]),
                         relative_z=relative_z, independent_vertical_speed=velocity,
                         normals=measurement.summary()['left']['normal_N'], reserve=estimate['reserve_fraction']))
    # Event scoring uses independently observed motion/separation times, NOT
    # the scripted onset of unloading or the estimator's own contact decisions.
    slip_matches = [e for e in events if not release and e['kind'] == 'slip_warning'
                    and truth_slip is not None and truth_loss is not None
                    and truth_slip <= e['time_s'] <= truth_loss+.2]
    loss_matches = [e for e in events if not release and e['kind'] == 'unexpected_loss'
                    and truth_loss is not None and truth_loss <= e['time_s'] <= truth_loss+.3]
    alarms = [e for e in events if e['kind'] in ('slip_warning', 'unexpected_loss')]
    false_events = [e for e in alarms if e not in slip_matches+loss_matches]
    if not release:
        observed_slip = slip_matches[0]['time_s'] if slip_matches else None
        observed_loss = loss_matches[0]['time_s'] if loss_matches else None
    result = dict(trial='intentional_release' if release else 'progressive_unloading',
        states_observed=sorted({r['state'] for r in rows}), events=events,
        truth_slip_onset_s=truth_slip, suspected_slip_s=observed_slip,
        slip_latency_s=observed_slip-truth_slip if observed_slip is not None and truth_slip is not None else None,
        truth_full_separation_s=truth_loss, estimated_loss_s=observed_loss,
        loss_latency_s=observed_loss-truth_loss if observed_loss is not None and truth_loss is not None else None,
        false_alarm_events=len(false_events), missed_slip_events=int(not release and truth_slip is not None and observed_slip is None),
        missed_loss_events=int(not release and truth_loss is not None and observed_loss is None),
        final_object_z_m=rows[-1]['z'], final_state=rows[-1]['state'], warnings=d.warning.number.tolist())
    result.update(held_pose_translation_max_m=max(p[0] for p in held_poses),
                  held_pose_rotation_max_deg=float(np.rad2deg(max(p[1] for p in held_poses))),
                  held_reserve_fraction_min=min(v for v in normal_reserves if v is not None))
    return result


if __name__ == '__main__':
    for release in (False, True):
        print(json.dumps(trial(release)))
