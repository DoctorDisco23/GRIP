"""Focused H5.1 contact semantics and integration, not mechanical regressions."""
from types import SimpleNamespace
import json

import mujoco as mj
import numpy as np
import pytest

from grip.contact import (GraspSensor, GraspMeasurement, decode_contact, friction_usage,
                          summarize, point_velocity, grasp_csv, draw_grasp)
from grip.mjplant import ASSET
from grip.contact_demo import run


def fixture():
    m = mj.MjModel.from_xml_path(str(ASSET))
    return m, mj.MjData(m), GraspSensor(m)


def contact(geom1=2, geom2=4, frame=None):
    return SimpleNamespace(geom1=geom1, geom2=geom2, frame=np.eye(3) if frame is None else frame,
                           pos=np.array([.01, .02, .03]), friction=np.array([.6, .6, .005, .0001, .0001]), dim=3)


def test_classification_order_and_exclusion():
    m, _, sensor = fixture()
    for pad, side in sensor.pads.items():
        assert sensor.classify(pad, sensor.object_geom) == side
        assert sensor.classify(sensor.object_geom, pad) == side
        assert sensor.classify(pad, m.geom('table').id) is None
    pads = list(sensor.pads)
    assert sensor.classify(*pads) is None
    assert sensor.classify(sensor.object_geom, m.geom('bridge').id) is None


def test_rotated_frame_and_opposite_geom_order_have_same_object_force():
    frame = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1.]])
    wrench = np.array([2, .3, .4, 0, 0, 0.])
    p = decode_contact(0, contact(frame=frame), wrench, 4, [.1, .2, .3])
    # Reverse normal and first tangent to retain a right-handed frame, and
    # reverse the corresponding physical wrench on geom2.
    reversed_frame = frame*np.array([-1, -1, 1])[:, None]
    reverse_wrench = np.array([2, .3, -.4, 0, 0, 0.])
    q = decode_contact(0, contact(4, 2, reversed_frame), reverse_wrench, 4, [.1, .2, .3])
    np.testing.assert_allclose(p.force_world_N, [-.3, 2, .4])
    np.testing.assert_allclose(q.force_world_N, p.force_world_N)
    np.testing.assert_allclose(p.relative_tangent_world_m_s, [.1, 0, .3])
    assert p.normal_N == 2 and p.tangent_N == pytest.approx(.5)
    assert p.utilization == pytest.approx(.5/1.2)


def test_multiple_points_sum_load_without_vector_cancellation():
    a = decode_contact(0, contact(), np.array([2, .3, .4, 0, 0, 0]), 4, [0, 1, 0])
    b = decode_contact(1, contact(4, 2), np.array([2, .3, .4, 0, 0, 0]), 4, [0, -1, 0])
    side = summarize([a, b], 2)
    assert side['normal_N'] == 4 and side['tangent_N'] == 1
    assert side['resultant_N'] == 0 and side['count'] == 2 and side['loaded_count'] == 2
    np.testing.assert_allclose(side['position_world_m'], [.01, .02, .03])
    assert side['tangent_speed_max_m_s'] == 1
    assert side['friction_min'] == side['friction_max'] == [.6, .6]
    measurement = GraspMeasurement(1, (a,), (b,), 1, 1).summary()
    assert measurement['bilateral'] and measurement['total_normal_N'] == 4
    assert measurement['imbalance_fraction'] == 0
    np.testing.assert_allclose(measurement['force_world_N'], 0)


@pytest.mark.parametrize('normal,tangent,mu,expected', [
    (0, [0, 0], [.6, .6], None), (1e-12, [0, 0], [.6, .6], None),
    (2, [.6, .2], [.6, .2], np.sqrt(.5)), (2, [0, 0], [0, 0], 0),
    (2, [1, 0], [0, .6], None), (2, [1.2, 0], [.6, .6], 1),
    (2, [1.3, 0], [.6, .6], 1.3/1.2)])
def test_friction_ellipse_and_zero_capacity(normal, tangent, mu, expected):
    actual = friction_usage(normal, tangent, mu)
    assert actual is None if expected is None else actual == pytest.approx(expected)


def test_no_contact_does_not_count_floor_support():
    m, d, sensor = fixture()
    for _ in range(10):
        t = d.time
        mj.mj_step(m, d)
    summary = sensor.read(d, t).summary()
    assert d.ncon > 0  # The object is touching its support.
    assert summary['total_normal_N'] == 0 and not summary['bilateral']
    assert summary['left']['position_world_m'] is None
    assert summary['left']['tangent_speed_max_m_s'] is None
    assert summary['imbalance_fraction'] is None
    assert set(grasp_csv(None)) == set(grasp_csv(summary))
    json.dumps(summary, allow_nan=False)


def test_inactive_geometric_candidate_is_not_force_contact():
    _, _, sensor = fixture()
    c = contact(list(sensor.pads)[0], sensor.object_geom)
    c.efc_address = -1
    summary = sensor.read(SimpleNamespace(ncon=1, contact=[c]), 0).summary()
    assert summary['left']['detected_count'] == 1
    assert summary['left']['count'] == 0 and not summary['left']['contact']


def test_point_velocity_matches_native_jacobian_including_rotation():
    m, d, _ = fixture()
    # Kinematic test fixture, not an experiment or teleoperation state update.
    d.qpos[m.joint('roll').qposadr[0]] = .7
    d.qvel[:] = np.linspace(.1, 1, m.nv)
    mj.mj_forward(m, d)
    gid = m.geom('left_pad').id
    position = d.geom_xpos[gid]+[.02, .01, -.01]
    jacp, jacr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
    mj.mj_jac(m, d, jacp, jacr, position, int(m.geom_bodyid[gid]))
    np.testing.assert_allclose(point_velocity(m, d, gid, position), jacp @ d.qvel, atol=1e-12)
    velocity = np.zeros(6)
    mj.mj_objectVelocity(m, d, mj.mjtObj.mjOBJ_GEOM, gid, velocity, 0)
    assert np.linalg.norm(point_velocity(m, d, gid, position)-velocity[3:]) > .001


def test_headless_measurement_sequence_and_equilibrium():
    first, results = run()
    assert first['left']['normal_N'] > 0 or first['right']['normal_N'] > 0
    for row in results:
        json.dumps(row, allow_nan=False)
    lift = next(row for row in results if row['phase'] == 'lifted')
    assert lift['external_force_world_N'] == pytest.approx([0, 0, 0], abs=1e-8)
    assert lift['grasp_force_world_N'][2] == pytest.approx(.15*9.81, abs=1e-5)
    assert max(lift['utilization_max']) < .2
    floor = results[0]
    assert floor['external_force_world_N'][2] == pytest.approx(.15*9.81, abs=1e-5)


def test_sensor_read_is_readonly_and_csv_overlay_integration():
    import cv2
    from grip.teleop import SimBridge, PhysicsLoop, TELEOP_PINCH, snapshot_csv
    from grip.conditioning import DEFAULT_LIFT, DEFAULT_ROLL
    b = SimBridge((TELEOP_PINCH, DEFAULT_LIFT, DEFAULT_ROLL))
    loop = PhysicsLoop(b)
    before_schema = set(snapshot_csv(loop.snapshot()))
    for i in range(25):
        b.step(i*.002)
    snapshot = loop.snapshot()
    assert snapshot['grasp']['solution_time_s'] == pytest.approx(.048)
    assert snapshot['sim_time_s'] == pytest.approx(.050)
    assert len(snapshot['force_history']) == 1
    assert set(snapshot_csv(snapshot)) == before_schema
    before = [a.copy() for a in (b.data.qpos, b.data.qvel, b.data.ctrl, b.data.qacc)]
    measured = b.grasp_sensor.read(b.data, .048)
    for old, current in zip(before, (b.data.qpos, b.data.qvel, b.data.ctrl, b.data.qacc)):
        np.testing.assert_array_equal(old, current)
    canvas = np.zeros((800, 1070, 3), np.uint8)
    draw_grasp(cv2, canvas, None, [], 640)
    draw_grasp(cv2, canvas, measured.summary(), snapshot['force_history'], 640)
    assert canvas.any()
