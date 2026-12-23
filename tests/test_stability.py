"""Focused H5.2 logic and integration tests; contact records below are synthetic fixtures."""
from dataclasses import replace
import json

import numpy as np
import pytest

from grip.contact import ContactPoint, GraspMeasurement
from grip.stability import GraspEstimator, GraspSettings, evidence, estimate_csv, draw_estimate
from grip.stability_demo import trial


def measurement(t, left=4, right=4, usage=.1, speed=0):
    def points(normal, side):
        if normal == 0:
            return ()
        tangent = usage*.6*normal
        return (ContactPoint(0, 2, 4, normal, tangent, (normal, 0, tangent, 0, 0, 0),
            (side*normal, 0, tangent), (side, 0, 0), (side*.02, 0, .1), (.6, .6), usage,
            (0, 0, -speed), speed),)
    lp, rp = points(left, 1), points(right, -1)
    return GraspMeasurement(float(t), lp, rp, len(lp), len(rp))


class Stream:
    def __init__(self):
        self.estimator = GraspEstimator()
        self.t = 0.0

    def feed(self, seconds, jaw=.027, roll=0, **kwargs):
        outputs = []
        for _ in range(round(seconds/.01)):
            outputs.append(self.estimator.update(measurement(self.t, **kwargs), jaw, roll))
            self.t += .01
        return outputs

    def stable(self):
        assert self.feed(.6)[-1]['state'] == 'STABLE'
        return self


def test_acquisition_unilateral_bilateral_stable_and_persistence():
    stream = Stream()
    assert stream.feed(.1, left=0, right=0)[-1]['state'] == 'FREE'
    assert stream.feed(.04, right=0)[-1]['state'] == 'FREE'
    assert stream.feed(.10, right=0)[-1]['state'] == 'UNILATERAL'
    out = stream.feed(.12)
    assert out[-1]['state'] == 'BILATERAL'
    assert stream.feed(.4)[-1]['state'] == 'STABLE'


def test_contact_schmitt_hysteresis():
    stream = Stream()
    assert stream.feed(.12, left=.11, right=0)[-1]['state'] == 'UNILATERAL'
    assert stream.feed(.12, left=.075, right=0)[-1]['state'] == 'UNILATERAL'
    assert stream.feed(.12, left=.049, right=0)[-1]['state'] == 'FREE'
    assert stream.feed(.12, left=.075, right=0)[-1]['state'] == 'FREE'


def test_friction_risk_hysteresis_and_stable_recovery():
    stream = Stream().stable()
    assert stream.feed(.04, usage=.9)[-1]['state'] == 'STABLE'
    assert stream.feed(.1, usage=.9)[-1]['state'] == 'MARGINAL'
    assert stream.feed(.4, usage=.72)[-1]['state'] == 'MARGINAL'
    assert stream.feed(.15, usage=.6)[-1]['state'] == 'MARGINAL'
    assert stream.feed(.25, usage=.6)[-1]['state'] == 'STABLE'


def test_normal_loading_hysteresis_and_reserve_units():
    stream = Stream().stable()
    out = stream.feed(.1)[-1]
    assert out['reserve_fraction'] == pytest.approx(.9)
    assert out['reserve_N'] == pytest.approx(4.32)
    assert stream.feed(.15, left=1.6, right=1.6)[-1]['state'] == 'STABLE'
    assert stream.feed(.15, left=1.4, right=1.4)[-1]['state'] == 'MARGINAL'
    assert stream.feed(.4, left=1.7, right=1.7)[-1]['state'] == 'MARGINAL'
    assert stream.feed(.4, left=2.2, right=2.2)[-1]['state'] == 'STABLE'


def test_persistence_uses_time_not_sample_count():
    estimator = GraspEstimator()
    for t in (0, .021, .049, .081, .12, .18, .24, .31, .4):
        out = estimator.update(measurement(t), .027)
    assert out['state'] == 'BILATERAL'
    assert estimator.update(measurement(.48), .027)['state'] == 'STABLE'


@pytest.mark.parametrize('usage,speed', [(.98, 0), (.1, .01)])
def test_usage_or_motion_alone_does_not_classify_slip(usage, speed):
    stream = Stream().stable()
    states = {o['state'] for o in stream.feed(.8, usage=usage, speed=speed)}
    assert 'SUSPECTED_SLIP' not in states and 'LOST' not in states


def test_compound_slip_persistence_and_clearing():
    stream = Stream().stable()
    assert stream.feed(.06, usage=.95, speed=.005)[-1]['state'] != 'SUSPECTED_SLIP'
    assert stream.feed(.04, usage=.95, speed=.005)[-1]['state'] == 'SUSPECTED_SLIP'
    assert stream.feed(.15)[-1]['state'] == 'SUSPECTED_SLIP'
    assert stream.feed(.25)[-1]['state'] == 'STABLE'


def test_short_contact_gaps_bridge_but_do_not_count_as_slip_evidence():
    stream = Stream().stable()
    stream.feed(.04, usage=.95, speed=.005)
    stream.feed(.01, left=0, right=0)
    assert stream.feed(.04, usage=.95, speed=.005)[-1]['state'] != 'SUSPECTED_SLIP'
    assert stream.feed(.04, usage=.95, speed=.005)[-1]['state'] == 'SUSPECTED_SLIP'


def test_long_evidence_gap_resets_slip_persistence():
    stream = Stream().stable()
    stream.feed(.06, usage=.95, speed=.005)
    stream.feed(.08)
    assert stream.feed(.06, usage=.95, speed=.005)[-1]['state'] != 'SUSPECTED_SLIP'


def test_unexpected_loss_latches_and_requires_contact_reacquisition():
    stream = Stream().stable()
    assert stream.feed(.08, left=0, right=0)[-1]['state'] != 'LOST'
    result = stream.feed(.15, left=0, right=0)[-1]
    assert result['state'] == 'LOST' and result['last_event']['kind'] == 'unexpected_loss'
    assert stream.feed(.5, left=0, right=0)[-1]['state'] == 'LOST'
    assert stream.feed(.6)[-1]['state'] == 'STABLE'


def test_explicit_release_not_unexpected_loss_or_slip():
    stream = Stream().stable()
    outputs = stream.feed(.2, jaw=0, usage=.99, speed=.1)
    outputs += stream.feed(.4, jaw=0, left=0, right=0)
    assert outputs[-1]['state'] == 'FREE'
    assert not any(o['slip_warning'] for o in outputs)
    assert any(e['kind'] == 'intentional_release' for e in stream.estimator.events)


def test_constant_low_command_is_not_automatically_a_release():
    stream = Stream()
    assert stream.feed(.6, jaw=.017)[-1]['state'] == 'STABLE'
    assert not stream.feed(.01, jaw=.017)[-1]['release_intent']
    assert stream.feed(.2, jaw=.017, left=0, right=0)[-1]['state'] == 'LOST'


def test_tracking_hold_is_not_open_command_and_sensing_continues():
    stream = Stream().stable()
    assert stream.feed(.3, jaw=None)[-1]['state'] == 'STABLE'
    result = stream.feed(.2, jaw=None, left=0, right=0)[-1]
    assert result['state'] == 'LOST' and not result['release_intent']


def test_rotation_command_does_not_veto_real_slip_or_create_alarm_alone():
    stream = Stream().stable()
    for i in range(30):
        result = stream.feed(.01, roll=i*.01)[-1]
    assert result['rotation_command_active'] and not result['slip_warning']
    assert stream.feed(.12, roll=.8, usage=.95, speed=.005)[-1]['state'] == 'SUSPECTED_SLIP'


def test_small_load_ratios_undefined_friction_and_nonfinite_input():
    stream = Stream()
    result = stream.feed(.3, left=.001, right=.001, usage=100, speed=10)[-1]
    assert result['state'] == 'FREE' and result['max_utilization'] is None
    assert not result['slip_warning']
    m = measurement(stream.t)
    bad = replace(m, right_points=(replace(m.right_points[0], tangent_speed_m_s=np.nan),))
    assert not stream.estimator.update(bad)['valid']
    no_friction = replace(m, solution_time_s=stream.t+.01,
        left_points=(replace(m.left_points[0], friction=(0, 0), utilization=0),),
        right_points=(replace(m.right_points[0], friction=(0, 0), utilization=0),))
    assert evidence(no_friction, .02)['reserve_N'] < 0


def test_time_gaps_and_duplicates_do_not_accumulate_persistence():
    stream = Stream()
    stream.feed(.05)
    assert not stream.estimator.update(measurement(stream.t-.01))['valid']
    stream.t += 1
    assert not stream.feed(.01)[-1]['valid']
    assert stream.feed(.1)[-1]['state'] != 'STABLE'
    assert stream.feed(.4)[-1]['state'] == 'STABLE'


@pytest.mark.parametrize('kwargs', [dict(contact_on_N=0), dict(usage_on=1.2),
    dict(usage_off=.9), dict(weak_on_N=3), dict(slip_speed_off_m_s=.01), dict(slip_persist_s=np.nan)])
def test_threshold_validation(kwargs):
    with pytest.raises(ValueError):
        GraspSettings(**kwargs)


def test_estimator_overlay_csv_and_bridge_integration():
    import cv2
    from grip.teleop import SimBridge, PhysicsLoop, TELEOP_PINCH, snapshot_csv
    from grip.conditioning import DEFAULT_LIFT, DEFAULT_ROLL
    b = SimBridge((TELEOP_PINCH, DEFAULT_LIFT, DEFAULT_ROLL))
    loop = PhysicsLoop(b)
    before = set(snapshot_csv(loop.snapshot()))
    controls = b.reference.copy()
    for i in range(25):
        b.step(i*.002)
    snapshot = loop.snapshot()
    assert snapshot['stability']['state'] == 'FREE'
    np.testing.assert_array_equal(b.reference, controls)
    assert before == set(snapshot_csv(snapshot))
    assert set(estimate_csv(None)) == set(estimate_csv(snapshot['stability']))
    json.dumps(snapshot['stability'], allow_nan=False)
    canvas = np.zeros((800, 1070, 3), np.uint8)
    draw_estimate(cv2, canvas, snapshot['stability'])
    assert canvas.any()


def test_raw_open_metadata_cannot_override_conditioned_actuator_command():
    from grip.teleop import SimBridge, TELEOP_PINCH
    from grip.conditioning import DEFAULT_LIFT, DEFAULT_ROLL
    from grip.intent import Command
    b = SimBridge((TELEOP_PINCH, DEFAULT_LIFT, DEFAULT_ROLL))
    b.arm(0)
    conditioned = Command(True, 'conditioned', .027, .027, .08, .5)
    raw_open = Command(True, 'raw open evidence', 0, 0, 0, 0)
    assert b.submit(0, conditioned, 0, raw_open)
    np.testing.assert_allclose(b.target, [.027, .027, .08, .5])
    assert b.operator_command == raw_open
    b.disarm('Tracking HOLD')
    assert b.operator_command is None


def test_two_physics_trials_use_independent_motion_and_separation_truth():
    loss = trial(False)
    release = trial(True)
    assert set(loss['states_observed']) == {'FREE', 'UNILATERAL', 'BILATERAL', 'STABLE', 'MARGINAL', 'SUSPECTED_SLIP', 'LOST'}
    assert loss['truth_slip_onset_s'] is not None and loss['truth_full_separation_s'] is not None
    assert 0 <= loss['slip_latency_s'] <= .2 and 0 <= loss['loss_latency_s'] <= .2
    for result in (loss, release):
        assert result['false_alarm_events'] == result['missed_slip_events'] == result['missed_loss_events'] == 0
        assert result['held_pose_translation_max_m'] < .0005
        assert result['held_pose_rotation_max_deg'] < 1
        assert not any(result['warnings'])
    assert release['final_state'] == 'FREE' and release['estimated_loss_s'] is None
