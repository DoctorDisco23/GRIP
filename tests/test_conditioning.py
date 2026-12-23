"""Focused H4.2 checks. No webcam, MuJoCo or timing-dependent assertions."""
from dataclasses import replace
import math

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from grip.conditioning import AxisSettings, IntentConditioner
from grip.intent import Calibration, Command, IntentSession


def command(jaw=.01, lift=.05, roll=0):
    return Command(True, 'synthetic raw', jaw, jaw, lift, roll)


def fast(rate=1000, deadband=0):
    return AxisSettings(1e6, deadband, rate)


def started(seed=None, settings=None):
    seed = seed or command()
    settings = settings or fast()
    f = IntentConditioner(settings, settings, settings)
    f.arm(seed)
    assert f.update(0, seed).valid
    return f


def test_explicit_initial_arm_and_valid_zero():
    f = IntentConditioner()
    zero = command(0, 0, 0)
    assert not f.update(0, zero).valid
    f.arm(zero)
    result = f.update(.02, zero)
    assert result.valid and result.left == result.right == result.lift == result.roll == 0


def test_constant_signal():
    f = started(settings=AxisSettings(2, 0, 1))
    for t in [.01, .035, .08, .15, .3]:
        out = f.update(t, command())
        assert out.valid and out.left == out.right == .01
        assert out.lift == .05 and out.roll == 0


def test_exact_step_response_with_independent_cutoffs():
    settings = [AxisSettings(fc, 0, 1000) for fc in (1, 2, 3)]
    f = IntentConditioner(*settings)
    f.arm(command(0, 0, 0)); f.update(0, command(0, 0, 0))
    out = f.update(.1, command(.03, .1, .8))
    expected = np.array([.03, .1, .8])*(1-np.exp(-2*math.pi*np.array([1, 2, 3])*.1))
    np.testing.assert_allclose([out.left, out.lift, out.roll], expected, atol=1e-14)


def test_variable_sampling_intervals_use_elapsed_time():
    for times in ([.1, .2], [.01, .04, .095, .16, .2]):
        f = started(command(0, 0, 0), AxisSettings(2, 0, 1000))
        for t in times:
            out = f.update(t, command(.02, .1, .5))
        expected = np.array([.02, .1, .5])*(1-math.exp(-2*math.pi*2*.2))
        np.testing.assert_allclose([out.left, out.lift, out.roll], expected, atol=1e-14)


@pytest.mark.parametrize('sign', [-1, 1])
def test_wraparound_uses_nearest_branch_and_saturates(sign):
    f = started(command(roll=sign*math.radians(179)))
    raw = command(roll=-sign*math.radians(179))
    result = f.update(.02, raw)
    assert f.unwrapped_roll == pytest.approx(sign*math.radians(181))
    assert result.roll == pytest.approx(sign*math.pi)  # No full reverse turn.
    result = f.update(.04, command(roll=sign*math.radians(178)))
    assert result.roll == pytest.approx(sign*math.radians(178))


def test_many_human_turns_do_not_make_continuous_wrist():
    f = started(command(roll=0))
    for i, degrees in enumerate([90, 179, -90, 0, 90], 1):
        out = f.update(i*.02, command(roll=math.radians(degrees)))
    assert f.unwrapped_roll == pytest.approx(math.radians(450))
    assert out.roll == math.pi
    # The hand must unwind accumulated intent before the bounded wrist can return.
    for i, degrees in enumerate([0, -90, 179, 90], 6):
        out = f.update(i*.02, command(roll=math.radians(degrees)))
    assert out.roll == pytest.approx(math.pi/2)


def test_exact_pi_tie_is_deterministic():
    for raw in [-math.pi, math.pi]:
        f = started(command(roll=0))
        assert f.update(.1, command(roll=raw)).roll == pytest.approx(-math.pi)


def test_rate_limits_both_directions_and_variable_dt():
    f = IntentConditioner(fast(.01), fast(.02), fast(.3))
    seed = command(0, 0, 0)
    f.arm(seed); previous = f.update(0, seed)
    previous_time = 0
    for t, target in [(.03, command(.034, .13, 1)), (.1, command(.034, .13, 1)),
                      (.15, command(0, 0, -1)), (.2, command(0, 0, -1))]:
        out = f.update(t, target)
        changes = abs(np.array([out.left-previous.left, out.lift-previous.lift, out.roll-previous.roll]))
        assert np.all(changes <= np.array([.01, .02, .3])*(t-previous_time)+1e-12)
        assert out.left == out.right
        previous, previous_time = out, t


def test_output_referenced_deadband_and_no_error_subtraction():
    f = started(command(0, 0, 0), fast(deadband=.001))
    out = f.update(.1, command(.001, .001, .001))
    assert out.left == out.lift == out.roll == 0  # Inclusive boundary.
    out = f.update(.2, command(.003, .003, .003))
    assert out.left == out.lift == pytest.approx(.003)
    assert out.roll == pytest.approx(.003)  # Full target, not target minus deadband.


def test_lpf_keeps_evolving_while_deadband_holds_output():
    f = started(command(0, 0, 0), AxisSettings(1, .001, 1000))
    assert f.update(.01, command(.002, .002, .002)).left == 0
    for t in np.arange(.02, .21, .01):
        out = f.update(float(t), command(.002, .002, .002))
    assert out.left > .001


def test_bounds_seed_and_linear_targets():
    f = started(command(-1, 10, 10))
    out = f.update(.01, command(1, -1, 10))
    assert out.left == out.right == .034 and out.lift == 0
    assert -math.pi <= out.roll <= math.pi


@pytest.mark.parametrize('bad', [None, Command(False, 'tracking lost'), command(np.nan),
    command(lift=np.inf), command(roll=None), replace(command(), right=.02)])
def test_invalid_values_clear_state_and_require_manual_arm(bad):
    f = started()
    out = f.update(.1, bad)
    assert not out.valid and all(getattr(out, k) is None for k in ('left', 'right', 'lift', 'roll'))
    assert f.needs_rearm and f.unwrapped_roll is None
    assert f._filtered is None and f._output is None
    assert not f.update(.2, command()).valid


@pytest.mark.parametrize('timestamp', [0, -.01, float('nan'), float('inf'), None, .3])
def test_bad_time_or_excessive_gap_disarms(timestamp):
    f = started()
    out = f.update(timestamp, command())
    assert not out.valid and f.needs_rearm and out.left is None


def test_recovery_slew_does_not_use_invalid_interval_or_old_filter():
    f = started(command(0, 0, 0), AxisSettings(1, 0, .01))
    before = f.update(.1, command(.03, .1, 1))
    f.update(.2, Command(False, 'lost'))
    assert not f.update(20, command()).valid
    f.arm(before)  # Explicit demo seed; H4.3 must supply actual robot coordinates.
    resumed = f.update(20.01, command(.034, .13, 2))
    assert resumed == replace(before, reason=resumed.reason)
    after = f.update(20.02, command(.034, .13, 2))
    assert 0 < after.left-before.left <= .01*.01+1e-12
    # This LPF was re-seeded from before, not its larger hidden pre-loss value.
    assert f._filtered[0] == pytest.approx(before.left+(1-math.exp(-2*math.pi*.01))*(.034-before.left))


def test_roll_branch_recovery_uses_explicit_reference():
    f = started(command(roll=math.radians(179)))
    seed = f.update(.02, command(roll=math.radians(179)))
    f.update(.04, Command(False, 'lost'))
    f.arm(seed)
    assert f.update(.06, command(roll=math.radians(-179))).roll == seed.roll
    assert f.unwrapped_roll == pytest.approx(math.radians(181))
    assert f.update(.08, command(roll=math.radians(-179))).roll == math.pi


@pytest.mark.parametrize('params', [(0, 0, 1), (-1, 0, 1), (1, -.1, 1), (1, 0, 0), (np.nan, 0, 1)])
def test_bad_settings(params):
    with pytest.raises(ValueError):
        AxisSettings(*params)


def test_session_tracking_loss_and_manual_recovery_integration():
    s = IntentSession()
    s.calibration = Calibration(.2, 1.2, Rotation.identity(), .8, .2)
    s.locked_hand = 'Right'
    p = np.zeros((21, 3)); p[9] = [0, 0, .08]
    p[5] = [-.03, 0, .06]; p[17] = [.03, 0, .06]; p[8] = [.04, 0, 0]
    image = np.full((21, 3), .5)
    raw = s.update(0, p, image, 'Right', 1)
    f = IntentConditioner(); f.arm(raw)
    seed = f.update(0, raw)
    assert not f.update(.02, s.update(.02)).valid
    assert not f.update(.04, s.update(.04, p, image, 'Right', 1)).valid
    s.toggle_pause()  # The actual H4.1 explicit re-arm path.
    f.arm(seed)
    assert f.update(.06, s.update(.06, p, image, 'Right', 1)).valid
    f.reset('Calibration changed')
    assert not f.update(.08, s.update(.08, p, image, 'Right', 1)).valid
