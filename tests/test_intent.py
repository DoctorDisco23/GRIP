"""Deterministic H4.1 checks; no camera, model asset or MuJoCo required."""
from dataclasses import replace
import math

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from grip.intent import (Calibration, IntentSession, extract_roll, observe,
                         palm_rotation, JAW_MAX, LIFT_MAX)


def landmarks(rotation=None, ratio=.5, wrist_y=.5):
    p = np.zeros((21, 3))
    p[9] = [0, 0, .08]
    p[5] = [-.03, 0, .06]
    p[17] = [.03, 0, .06]
    p[4] = [.01, -.02, .03]
    p[8] = p[4]+[0, 0, .08*ratio]  # Depth-only separation verifies 3D distance.
    if rotation is not None:
        p = rotation.apply(p)
    image = np.full((21, 3), .5)
    image[0, 1] = wrist_y
    return p, image


def sample(t=0, ratio=.5, wrist_y=.5, rotation=None, hand='Right'):
    p, image = landmarks(rotation, ratio, wrist_y)
    return observe(t, p, image, hand)


def complete():
    return Calibration(closed=.2, opened=1.2, neutral=Rotation.identity(), lower=.8, upper=.2)


@pytest.mark.parametrize('ratio,y,jaw,lift', [(.2, .8, JAW_MAX, 0), (1.2, .2, 0, LIFT_MAX),
    (.7, .5, JAW_MAX/2, LIFT_MAX/2), (0, 1.5, JAW_MAX, 0), (5, -.5, 0, LIFT_MAX)])
def test_mapping_and_saturation(ratio, y, jaw, lift):
    c = complete().command(sample(ratio=ratio, wrist_y=y))
    assert c.valid and c.left == c.right
    assert c.left == pytest.approx(jaw)
    assert c.lift == pytest.approx(lift)
    assert c.roll == pytest.approx(0)


def test_normalized_world_distance():
    p, image = landmarks(ratio=.75)
    a, b = observe(0, p, image, 'Left'), observe(1, p*3+2, image, 'Left')
    assert a.pinch_distance == pytest.approx(.06)
    assert a.pinch_ratio == pytest.approx(.75)
    assert b.pinch_ratio == pytest.approx(a.pinch_ratio)


@pytest.mark.parametrize('kwargs', [dict(closed=-1), dict(opened=np.nan), dict(closed=.5, opened=.55),
    dict(closed=1, opened=.2), dict(lower=.6, upper=.55), dict(lower=.2, upper=.8),
    dict(lower=1.2), dict(upper=-.1), dict(neutral='bad')])
def test_reject_bad_calibration(kwargs):
    with pytest.raises(ValueError):
        Calibration(**kwargs)


def test_window_mean_and_atomic_failure():
    s = IntentSession()
    for t in np.linspace(0, .5, 12):
        p, image = landmarks(ratio=.2+float(t)*.1)
        s.update(float(t), p, image, 'Right', 1)
    s.calibrate('1')
    assert s.calibration.closed == pytest.approx(.225)  # Window mean, not final .25.
    old = s.calibration
    with pytest.raises(ValueError, match='Open pinch'):
        s.calibrate('2')
    assert s.calibration is old
    assert s.locked_hand == 'Right'
    s.reset()
    assert s.locked_hand is None and s.calibration == Calibration()


def test_minimum_calibration_separation_boundary():
    Calibration(closed=.5, opened=.6, lower=.6, upper=.5)
    with pytest.raises(ValueError):
        Calibration(closed=.5, opened=.599)
    with pytest.raises(ValueError):
        Calibration(lower=.6, upper=.501)


@pytest.mark.parametrize('times', [[0], np.linspace(0, .1, 8), [0, .01, .02, .03, .04, .05, .06, .5],
                                  np.linspace(0, 1, 8), [0, .1, .2, .3, .3, .4, .5, .6]])
def test_insufficient_or_discontinuous_window(times):
    with pytest.raises(ValueError):
        Calibration().capture('1', [sample(float(t)) for t in times])


def test_all_calibration_keys_and_rotation_mean():
    c = Calibration()
    for key, ratio, y in [('1', .2, .5), ('2', 1.2, .5), ('4', .5, .8), ('5', .5, .2)]:
        c = c.capture(key, [sample(float(t), ratio, y) for t in np.linspace(0, .5, 12)])
    # Rotations on either side of the quaternion/angle boundary average near pi, not zero.
    samples = [sample(float(t), rotation=Rotation.from_euler('z', deg, degrees=True))
               for t, deg in zip(np.linspace(0, .5, 12), [179, -179]*6)]
    c = c.capture('3', samples)
    assert abs(abs(extract_roll(Rotation.identity(), c.neutral))-math.pi) < 1e-8
    assert c.command(samples[0]).valid
    with pytest.raises(ValueError):
        c.capture('6', samples)
    with pytest.raises(ValueError):
        c.capture('3', samples[:-1]+[replace(samples[-1], hand='Left')])


@pytest.mark.parametrize('degrees', [-179, -90, 0, 90, 179, 180, 181, -181])
def test_synthetic_roll_and_angle_boundary(degrees):
    reference = Rotation.from_euler('xyz', [20, -30, 40], degrees=True)
    expected = (math.radians(degrees)+math.pi) % (2*math.pi)-math.pi
    current = reference*Rotation.from_euler('z', degrees, degrees=True)
    result = extract_roll(reference, palm_rotation(landmarks(current)[0]))
    assert result == pytest.approx(expected)
    # q and -q represent the same rotation and must yield the same twist.
    assert extract_roll(reference, Rotation.from_quat(-current.as_quat())) == pytest.approx(expected)


def test_swing_twist_and_degenerate_twist():
    ref = Rotation.identity()
    current = Rotation.from_euler('x', 60, degrees=True)*Rotation.from_euler('z', 45, degrees=True)
    assert extract_roll(ref, current) == pytest.approx(math.pi/4)
    swing = Rotation.from_euler('x', 180, degrees=True)
    assert extract_roll(ref, swing) is None
    assert not complete().command(sample(rotation=swing)).valid


@pytest.mark.parametrize('kind', ['nan', 'shape', 'zero_scale', 'collinear', 'none'])
def test_invalid_landmarks(kind):
    p, image = landmarks()
    if kind == 'nan':
        p[4, 0] = np.nan
    elif kind == 'shape':
        p = p[:20]
    elif kind == 'zero_scale':
        p[9] = p[0]
    elif kind == 'collinear':
        p[17] = p[5]+[0, 0, .01]
    else:
        p = None
    with pytest.raises(ValueError):
        observe(0, p, image, 'Right')


def test_invalid_commands_are_not_zero():
    assert complete().command(None).left is None
    assert not Calibration().command(sample()).valid
    assert not complete().command(replace(sample(), pinch_ratio=np.nan)).valid
    c = complete().command(sample(ratio=1.2, wrist_y=.8))
    assert c.valid and c.left == c.right == c.lift == c.roll == 0


def ready_session():
    s = IntentSession()
    s.calibration = complete()
    s.locked_hand = 'Right'
    p, image = landmarks()
    assert s.update(0, p, image, 'Right', 1).valid
    return s, p, image


@pytest.mark.parametrize('problem', ['loss', 'two_hands', 'wrong_hand', 'gap', 'bad_timestamp', 'invalid_points'])
def test_hand_lock_loss_latch_and_explicit_resume(problem):
    s, p, image = ready_session()
    old = s.calibration
    if problem == 'loss':
        c = s.update(.05)
    elif problem == 'two_hands':
        c = s.update(.05, p, image, 'Right', 2)
    elif problem == 'wrong_hand':
        c = s.update(.05, p, image, 'Left', 1)
    elif problem == 'gap':
        c = s.update(.5, p, image, 'Right', 1)
    elif problem == 'bad_timestamp':
        c = s.update(0, p, image, 'Right', 1)
    else:
        c = s.update(.05, np.zeros((21, 3)), image, 'Right', 1)
    assert not c.valid and c.left is None and c.roll is None
    assert s.calibration is old and not s.history
    assert not s.update(.55, p, image, 'Right', 1).valid  # No silent reacquisition.
    with pytest.raises(ValueError):
        s.calibrate('3')
    s.toggle_pause()
    assert s.command().valid


def test_pause_and_wrong_hand_resume():
    s, p, image = ready_session()
    s.toggle_pause()
    assert not s.command().valid and s.command().left is None
    s.update(.05, p, image, 'Left', 1)
    with pytest.raises(ValueError):
        s.toggle_pause()
    assert not s.command().valid
    s.update(.1, p, image, 'Right', 1)
    s.toggle_pause()
    assert s.command().valid


def test_precalibration_hand_change_clears_window():
    s = IntentSession()
    for t in np.linspace(0, .4, 10):
        p, image = landmarks()
        s.update(float(t), p, image, 'Left', 1)
    s.update(.45, p, image, 'Right', 1)
    with pytest.raises(ValueError):
        s.calibrate('1')
