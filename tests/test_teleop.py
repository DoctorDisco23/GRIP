"""H4.3 focused bridge checks and actual headless physics; no camera/viewer."""
import multiprocessing as mp
import argparse
import queue
import time

import numpy as np
import pytest

from grip.camera import put_latest
from grip.conditioning import IntentConditioner, DEFAULT_LIFT, DEFAULT_ROLL
from grip.intent import Command
from grip.teleop import SimBridge, PhysicsLoop, TELEOP_PINCH, stop_camera
from grip.webcam_demo import add_options, make_conditioner

SETTINGS = (TELEOP_PINCH, DEFAULT_LIFT, DEFAULT_ROLL)


def cmd(jaw=.027, lift=.0952, roll=.8):
    return Command(True, 'synthetic intent', jaw, jaw, lift, roll)


def bridge():
    return SimBridge(SETTINGS)


def test_shared_cli_keeps_standalone_and_teleop_defaults_distinct():
    parser = argparse.ArgumentParser()
    add_options(parser)
    assert make_conditioner(parser.parse_args([])).settings[0].cutoff_hz == 3
    parser = argparse.ArgumentParser()
    add_options(parser, SETTINGS)
    setting = make_conditioner(parser.parse_args([])).settings[0]
    assert setting.cutoff_hz == .8 and setting.deadband == .0005


def test_named_actuator_mapping_and_limits():
    b = bridge()
    assert b.model.opt.timestep == .002 and b.model.opt.noslip_iterations == 10
    np.testing.assert_allclose(b.upper, [.034, .034, .130, np.pi])
    for name, axis in [('left_slide', [1, 0, 0]), ('right_slide', [-1, 0, 0]),
                       ('lift', [0, 0, 1]), ('roll', [0, 0, 1])]:
        np.testing.assert_allclose(b.model.joint(name).axis, axis)
    seed = b.arm(0)
    assert seed.left == seed.right == 0 and seed.lift == seed.roll == 0
    assert b.submit(0, cmd(1, 1, 10), 0)
    np.testing.assert_allclose(b.target, b.upper)
    b.step(0)
    np.testing.assert_allclose(b.data.ctrl[b.ids], b.rates*.002)
    assert not np.array_equal(b.data.qpos[b.qids], b.data.ctrl[b.ids])


@pytest.mark.parametrize('stamp,now', [(-1, 0), (1, 0), (np.nan, 0), (0, np.inf)])
def test_bad_or_stale_timestamps_hold(stamp, now):
    b = bridge(); b.arm(0)
    before = b.reference.copy()
    assert not b.submit(stamp, cmd(), now)
    assert not b.armed
    np.testing.assert_array_equal(b.reference, before)


def test_duplicate_packets_disarm_and_no_automatic_recovery():
    b = bridge(); b.arm(0)
    assert b.submit(.1, cmd(), .1)
    b.step(.1); before = b.reference.copy()
    assert not b.submit(.1, cmd(), .11)
    assert not b.submit(.12, cmd(), .12)
    b.step(.12)
    np.testing.assert_array_equal(b.reference, before)


def test_prearm_inflight_frame_is_dropped_without_moving_or_disarming():
    b = bridge(); b.arm(1)
    assert not b.submit(.99, cmd(), 1.01)
    assert b.armed and b.target is None
    assert b.submit(1.02, cmd(), 1.03)


@pytest.mark.parametrize('command', [Command(False, 'tracking lost'), None,
                                   Command(True, 'bad', .02, .03, .1, 0)])
def test_invalid_inputs_hold_last_applied_not_zero(command):
    b = bridge(); b.arm(0); b.submit(0, cmd(), 0)
    for i in range(50):
        b.step(i*.002)
    before = b.reference.copy()
    assert not b.submit(.1, command, .1)
    for i in range(50, 100):
        b.step(i*.002)
    np.testing.assert_array_equal(b.reference, before)
    assert before[0] > 0 and before[2] > 0


def test_watchdog_runs_without_camera_or_gui_messages():
    b = bridge(); b.arm(0); b.submit(0, cmd(), 0)
    for i in range(200):
        b.step(i*.002)
    assert not b.armed and 'timeout' in b.reason
    assert b.data.time == pytest.approx(.4)
    held = b.reference.copy()
    for i in range(200, 300):
        b.step(i*.002)
    np.testing.assert_array_equal(b.reference, held)


def test_latest_slot_does_not_queue_obsolete_frames():
    slot = queue.Queue(maxsize=1)
    for i in range(100):
        put_latest(slot, i)
    assert slot.qsize() == 1 and slot.get_nowait() == 99


def test_headless_conditioned_grasp_lift_roll_hold_and_recovery():
    b = bridge()
    f = IntentConditioner(*SETTINGS)
    f.arm(b.arm(0))
    peak = np.zeros(4)
    max_change = np.zeros(4)
    previous = b.reference.copy()
    for i in range(4500):  # 9 simulated seconds, independent 33 Hz intent / 500 Hz physics.
        t = i*.002
        raw = cmd(.027, .0952 if t >= 2.5 else 0, .8 if t >= 5.5 else 0)
        if i % 15 == 0:
            assert b.submit(t, f.update(t, raw), t)
        b.step(t)
        peak = np.maximum(peak, abs(b.data.actuator_force[b.ids]))
        max_change = np.maximum(max_change, abs(b.reference-previous))
        previous = b.reference.copy()
    q = b.data.qpos[b.qids].copy()
    object_z = float(b.data.xpos[b.model.body('object').id, 2])
    assert .018 < q[0] < .023 and .018 < q[1] < .023
    assert .085 < q[2] < .10 and abs(q[3]-.8) < .03
    assert object_z > .10
    assert np.all(max_change <= b.rates*.002+1e-12)
    held = b.reference.copy()
    b.submit(9, Command(False, 'Paused'), 9)
    for i in range(250):
        b.step(9+i*.002)
    np.testing.assert_array_equal(b.reference, held)
    measured = b.data.qpos[b.qids].copy()
    seed = b.arm(9.5)
    assert seed.left == pytest.approx(np.clip(np.mean(measured[:2]), 0, .034))
    assert seed.lift == pytest.approx(np.clip(measured[2], 0, .130))
    assert seed.roll == pytest.approx(np.clip(measured[3], -np.pi, np.pi))
    assert seed.left < held[0]  # Contact preload makes actual position != servo target.
    # The operator restores a fresh observation BEFORE pressing Space. Without
    # this, H4.2 correctly rejects a seed followed by an excessive frame gap.
    f.update(9.5, Command(False, 'Paused: fresh observation before re-arm'))
    f.arm(seed)
    first = f.update(9.51, cmd())
    assert b.submit(9.51, first, 9.51)
    np.testing.assert_array_equal(b.reference, held)  # Arm/submit never jumps controls.
    before_q = b.data.qpos.copy()
    b.step(9.51)
    assert np.all(abs(b.reference-held) <= b.rates*.002+1e-12)
    assert not np.array_equal(b.data.qpos, before_q)  # Physics continues while targets slew.
    assert not b.data.warning.number.any()
    print(dict(actual_joints=q.tolist(), object_z_m=object_z, peak_effort=peak.tolist(),
               max_target_increment=max_change.tolist(), rearm_seed=[seed.left, seed.lift, seed.roll]))


def test_physics_thread_advances_and_stops_without_inference():
    b = bridge(); loop = PhysicsLoop(b)
    loop.start()
    try:
        time.sleep(.08)
        snapshot = loop.snapshot()
        assert snapshot['sim_time_s'] > 0 and snapshot['physics_hz'] > 0
        assert not snapshot['armed'] and loop.error is None
    finally:
        loop.close()
    assert not loop.thread.is_alive()


def test_spawned_camera_process_shutdown_without_camera():
    ctx = mp.get_context('spawn')
    slot, stop = ctx.Queue(maxsize=1), ctx.Event()
    process = ctx.Process(target=time.sleep, args=(20,))
    process.start()
    stop_camera(process, stop, slot)  # Exercise bounded termination of a blocked worker.
    assert not process.is_alive() and stop.is_set()
