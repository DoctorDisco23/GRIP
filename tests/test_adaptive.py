"""H5.3 synthetic controller fixtures and focused native-physics integration."""
from dataclasses import replace
import json

import numpy as np
import pytest

from grip.adaptive import AdaptiveGrip, ForceSettings, pad_load, force_csv, draw_force_control
from grip.contact import ContactPoint, GraspMeasurement
from grip.intent import Command


def measurement(t, normal=2.2, tangent=.73575, mu=(.6, .6), right=True):
    def points(sign):
        return (ContactPoint(0, 2, 4, normal, tangent, (normal, 0, tangent, 0, 0, 0),
            (sign*normal, 0, tangent), (sign, 0, 0), (sign*.02, 0, .1), mu,
            tangent/(max(min(mu), 1e-9)*normal) if normal else None, (0, 0, 0), 0),)
    return GraspMeasurement(float(t), points(1), points(-1) if right else (), 1, int(right))


def estimate(state='STABLE', usage=.5):
    return dict(valid=True, state=state, max_utilization=usage)


def ready(normal=2.2, tangent=.73575, settings=None):
    controller = AdaptiveGrip('adaptive', settings)
    for i in range(35):
        controller.update(measurement(i*.02, normal, tangent), estimate(), .027, .025, True, .027)
    assert controller._acquired
    return controller


@pytest.mark.parametrize('normal,direction', [(1, 1), (4, -1)])
def test_feedback_sign_and_bounded_increment(normal, direction):
    controller = ready(normal, tangent=0)
    target = controller.update(measurement(.70, normal, 0), estimate(), .027, .025, True, .027)
    assert np.sign(target-.025) == direction
    assert abs(target-.025) <= controller.settings.correction_rate_m_s*.02+1e-12


def test_anisotropic_requirement_and_no_tangential_cancellation():
    m = measurement(0, normal=2, tangent=np.hypot(.6, .4), mu=(.6, .2))
    p = replace(m.left_points[0], wrench_contact=(2, .6, .4, 0, 0, 0))
    n, t, mu, unreliable = pad_load([p], .01)
    assert t/mu == pytest.approx(np.sqrt(5)) and not unreliable
    assert n == 2
    assert pad_load([p, p], .01)[1] == pytest.approx(2*t)


def test_force_floor_unloaded_grasp_deadband_and_noise():
    controller = ready(normal=2.2, tangent=0)
    for i, n in enumerate([2.17, 2.23]*5, 35):
        q = controller.update(measurement(i*.02, n, 0), estimate(), .027, .025, True, .027)
        assert q == .025
        assert controller.target_N >= 2.2


def test_no_unilateral_autonomous_increment_and_acquisition_dwell():
    controller = AdaptiveGrip('adaptive')
    q = controller.update(measurement(0, right=False), estimate('UNILATERAL'), .027, .025, True, .027)
    assert q == .027 and not controller._acquired  # Only follows the human baseline.
    for i in range(1, 5):
        q = controller.update(measurement(i*.02), estimate('BILATERAL'), .027, .025, True, .027)
        assert q == .025 and not controller._acquired
    for i in range(5, 12):
        controller.update(measurement(i*.02), estimate('BILATERAL'), .027, .025, True, .027)
    assert controller._acquired
    assert controller.update(measurement(.24, right=False), estimate('UNILATERAL'), .03, .025, True, .03) == .025


def test_saturation_and_applied_reference_antiwindup():
    controller = ready(normal=1, tangent=3, settings=ForceSettings(max_normal_N=4))
    for i in range(35, 65):
        q = controller.update(measurement(i*.02, 1, 3), estimate('MARGINAL', .99), .027, .025, True, .027)
        assert q <= .025+.012*.02+1e-12
        assert controller.target_N <= 3.75
        assert controller.flags and controller.warning
    assert controller.update(measurement(1.3, 3.75, 0), estimate(), .027, .025, True, .027) <= .025+.00024


def test_near_zero_friction_and_invalid_measurements_do_not_explode():
    controller = ready(normal=2.2)
    q = controller.update(measurement(.70, mu=(0, 1e-12)), estimate('MARGINAL', 1), .027, .025, True, .027)
    assert np.isfinite(q) and controller.target_N <= 7.75 and controller.warning
    assert controller.update(None, estimate(), .027, .025, True, .027) == .025
    assert controller.state == 'INVALID_MEASUREMENT'
    bad = measurement(.72)
    bad = replace(bad, left_points=(replace(bad.left_points[0], normal_N=np.nan),))
    assert controller.update(bad, estimate(), .027, .025, True, .027) == .025


def test_timing_gap_duplicate_and_update_period():
    controller = ready(normal=1, tangent=0)
    last = controller.jaw_target
    assert controller.update(measurement(.685, 1, 0), estimate(), .027, .025, True, .027) == last
    assert controller.update(measurement(.685, 1, 0), estimate(), .027, .025, True, .027) == .025
    assert controller.state == 'INVALID_TIME'
    controller.update(measurement(.7), estimate(), .027, .025, True, .027)
    assert controller.update(measurement(2), estimate(), .027, .025, True, .027) == .025
    assert controller.state == 'MEASUREMENT_GAP'


def test_hold_release_priority_and_finite_intervention():
    controller = ready(normal=1, tangent=1)
    controller.update(measurement(.70, 1, 1), estimate('SUSPECTED_SLIP', 1), .027, .025, True, .027)
    assert controller.intervention
    for i in range(36, 76):
        controller.update(measurement(i*.02, 1, 1), estimate('SUSPECTED_SLIP', 1), .027, .025, True, .027)
    assert not controller.intervention  # No retrigger while risk persists.
    measured = list(controller.measured)
    assert controller.update(measurement(1.52), estimate(), .027, .025, False, 0) == .025
    assert controller.state == 'HOLD' and not controller._acquired
    assert controller.measured == measured  # No invented zero-force telemetry.
    controller.update(measurement(1.54), estimate(), .027, .025, True, 0)
    assert controller.state == 'HUMAN_RELEASE' and not controller._acquired


def test_intervention_is_not_reported_as_applied_during_unilateral_hold():
    controller = ready(normal=1, tangent=1)
    controller.update(measurement(.70, 1, 1), estimate('SUSPECTED_SLIP', 1), .027, .025, True, .027)
    assert controller.intervention
    q = controller.update(measurement(.72, 1, 1, right=False), estimate('SUSPECTED_SLIP', 1), .027, .025, True, .027)
    assert q == .025 and controller.state == 'UNILATERAL_HOLD'
    assert not controller.intervention and controller.target_N is None


def test_high_force_unloads_and_correction_position_bounds():
    controller = ready(normal=10, tangent=0)
    q = controller.update(measurement(.70, 10, 0), estimate(), .027, .03, True, .027)
    assert q < .03 and controller.violation and controller.warning
    controller = ready(normal=1, tangent=3)
    q = controller.update(measurement(.70, 1, 3), estimate(), .034, .034, True, .034)
    assert q <= .034 and 'correction_or_position_limit' in controller.flags


def test_force_guard_cannot_silently_exceed_correction_bound():
    controller = ready(normal=100, tangent=0)
    applied = .03
    for i in range(35, 100):
        applied = controller.update(measurement(i*.02, 100, 0), estimate(), .034, applied, True, .034)
        assert applied >= .034-controller.settings.correction_m-1e-12
    assert controller.warning and controller.violation


def test_over_limit_during_hold_warns_without_autonomous_unloading():
    controller = ready(normal=10, tangent=0)
    controller.update(measurement(.7, 10, 0), estimate(), .027, .03, False, .027)
    controller.observe_limit(measurement(.7, 10, 0), .03)
    assert controller.jaw_target == .03 and controller.state == 'HOLD'
    assert controller.violation and 'HOLD' in controller.warning


def test_bridge_mode_changes_release_hold_and_csv_overlay():
    import cv2
    from grip.teleop import SimBridge, PhysicsLoop, TELEOP_PINCH, snapshot_csv
    from grip.conditioning import DEFAULT_LIFT, DEFAULT_ROLL
    b = SimBridge((TELEOP_PINCH, DEFAULT_LIFT, DEFAULT_ROLL))
    b.arm(0)
    close = Command(True, 'close', .027, .027, 0, 0)
    for i in range(1000):
        if i % 15 == 0:
            b.submit(i*.002, close, i*.002)
        b.step(i*.002)
    before = b.reference.copy()
    b.set_grasp_mode('adaptive')
    np.testing.assert_array_equal(b.reference, before)
    for i in range(1000, 1400):
        if i % 15 == 0:
            b.submit(i*.002, close, i*.002)
        b.step(i*.002)
    before = b.reference.copy()
    open_request = Command(True, 'raw open', 0, 0, 0, 0)
    b.submit(2.8, close, 2.8, open_request)
    b.step(2.8)
    assert b.reference[0] < before[0] and b.force_control.state == 'HUMAN_RELEASE'
    assert before[0]-b.reference[0] <= .02*.002+1e-12
    b.disarm('Tracking loss')
    held = b.reference.copy()
    for i in range(100):
        b.step(2.802+i*.002)
    np.testing.assert_array_equal(b.reference, held)
    b.set_grasp_mode('position')
    np.testing.assert_array_equal(b.reference, held)
    snapshot = PhysicsLoop(b).snapshot()
    assert 'force_control_mode' in snapshot_csv(snapshot)
    assert set(force_csv(None)) == set(force_csv(snapshot['force_control']))
    json.dumps(snapshot['force_control'], allow_nan=False)
    canvas = np.zeros((800, 1070, 3), np.uint8)
    draw_force_control(cv2, canvas, snapshot['force_control'])
    assert canvas.any()


@pytest.mark.parametrize('kwargs', [dict(gain_m_N_s=0), dict(max_normal_N=2),
    dict(safety_factor=.5), dict(correction_m=.1), dict(filter_hz=np.nan)])
def test_settings(kwargs):
    with pytest.raises(ValueError):
        ForceSettings(**kwargs)


def test_paired_recovery_and_limit_failure():
    from grip.adaptive_demo import trial
    baseline = trial('position', 'recovery')
    adaptive = trial('adaptive', 'recovery')
    limited = trial('adaptive', 'infeasible')
    assert baseline['retained'] and adaptive['retained']
    assert adaptive['mean_normal_N'][0] < baseline['mean_normal_N'][0]
    assert 0 < adaptive['slip_displacement_m'] < .01
    assert adaptive['recovery_latency_s'] is not None and adaptive['recovery_latency_s'] < .5
    assert adaptive['samples_over_limit'] == limited['samples_over_limit'] == 0
    assert adaptive['hold_reference_change_m'] == 0
    assert not limited['retained'] and limited['warning_seen']
