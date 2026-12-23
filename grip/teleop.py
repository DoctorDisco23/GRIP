"""H4.3 simulation-only live teleoperation: python -m grip.teleop."""
import argparse
from collections import deque
import csv
from dataclasses import asdict, replace
import json
import math
import multiprocessing as mp
import queue
import threading
import time

import mujoco as mj
import numpy as np

from .camera import camera_worker
from .conditioning import AxisSettings, DEFAULT_LIFT, DEFAULT_ROLL, values
from .contact import GraspSensor, draw_grasp, grasp_csv
from .stability import GraspEstimator, GraspSettings, draw_estimate, estimate_csv
from .adaptive import AdaptiveGrip, ForceSettings, draw_force_control, force_csv
from .intent import Command, IntentSession, JAW_MAX, LIFT_MAX
from .mjplant import ASSET
from .webcam_demo import add_options, make_conditioner, draw, csv_row

TELEOP_PINCH = AxisSettings(.8, .0005, .020)


class SimBridge:
    """Owned under PhysicsLoop.lock. Only controls, never qpos, drive motion."""

    def __init__(self, settings, stale_s=.25, grasp_settings=None, grasp_mode='position', force_settings=None):
        if not math.isfinite(stale_s) or stale_s <= 0:
            raise ValueError('Command timeout must be positive and finite')
        self.model = mj.MjModel.from_xml_path(str(ASSET))
        self.data = mj.MjData(self.model)
        names = ('left', 'right', 'lift', 'roll')
        joints = ('left_slide', 'right_slide', 'lift', 'roll')
        self.ids = [self.model.actuator(n+'_cmd').id for n in names]
        self.qids = [self.model.joint(n).qposadr[0] for n in joints]
        for aid, name in zip(self.ids, joints):
            jid = self.model.joint(name).id
            if (self.model.actuator_trntype[aid] != mj.mjtTrn.mjTRN_JOINT
                    or self.model.actuator_trnid[aid, 0] != jid
                    or not np.allclose(self.model.actuator_gear[aid], [1, 0, 0, 0, 0, 0])):
                raise ValueError('Teleoperation requires the existing unit-gear joint position servos')
            gain = self.model.actuator_gainprm[aid, 0]
            if gain <= 0 or self.model.actuator_biasprm[aid, 1] != -gain:
                raise ValueError('Expected position-servo gain/bias semantics')
        self.lower = np.maximum(self.model.actuator_ctrlrange[self.ids, 0], [0, 0, 0, -math.pi])
        self.upper = np.minimum(self.model.actuator_ctrlrange[self.ids, 1], [JAW_MAX, JAW_MAX, LIFT_MAX, math.pi])
        self.rates = np.array([settings[0].max_rate, settings[0].max_rate,
                               settings[1].max_rate, settings[2].max_rate])
        self.reference = np.clip(self.data.ctrl[self.ids].copy(), self.lower, self.upper)
        self.stale_s = stale_s
        self.armed = False
        self.reason = 'Startup: holding existing bounded reference'
        self.target = None
        self.last_packet = None
        self.last_valid = None
        self.armed_at = None
        mj.mj_forward(self.model, self.data)
        self.grasp_sensor = GraspSensor(self.model)
        self.grasp = self.grasp_summary = None
        self.force_history = deque(maxlen=101)
        self._sense_steps = 0
        self.estimator = GraspEstimator(grasp_settings)
        self.stability = None
        self.operator_command = None
        self.force_control = AdaptiveGrip(grasp_mode, force_settings)

    def disarm(self, reason):
        self.armed = False
        self.target = None
        self.reason = reason
        self.operator_command = None
        self.force_control.reset(float(np.mean(self.reference[:2])), 'HOLD')

    def set_grasp_mode(self, mode):
        self.force_control.set_mode(mode, float(np.mean(self.reference[:2])))

    def arm(self, now):
        """Sample actual joints without changing the last applied control targets."""
        if not math.isfinite(now):
            raise ValueError('Invalid arm timestamp')
        q = self.data.qpos[self.qids]
        if not np.isfinite(q).all():
            raise ValueError('Invalid simulated joint state')
        jaw = float(np.clip(np.mean(q[:2]), 0, JAW_MAX))
        seed = Command(True, 'Measured simulated joints', jaw, jaw,
                       float(np.clip(q[2], 0, LIFT_MAX)), float(np.clip(q[3], -math.pi, math.pi)))
        self.armed = True
        self.armed_at = now
        self.last_valid = now
        self.last_packet = None
        self.target = None
        self.operator_command = None
        self.reason = 'Armed: awaiting fresh conditioned sample'
        self.force_control.reset(float(np.mean(self.reference[:2])), 'WAITING_FOR_ACQUISITION')
        return seed

    def submit(self, stamp, command, now, operator_command=None):
        try:
            v = values(command)
            if (not math.isfinite(stamp) or not math.isfinite(now) or stamp > now
                    or now-stamp > self.stale_s
                    or (self.last_packet is not None and stamp <= self.last_packet)):
                raise ValueError('Stale, future or non-monotonic command')
        except (TypeError, ValueError) as error:
            self.disarm(str(error))
            return False
        if not self.armed:
            return False
        if stamp < self.armed_at:
            return False  # In-flight pre-arm camera frame: wait for a newer one.
        self.target = np.clip([v[0], v[0], v[1], v[2]], self.lower, self.upper)
        self.last_packet = stamp
        self.last_valid = stamp  # Measurement time, not delayed delivery time.
        # Raw intent is observer evidence and, only in adaptive mode, a priority
        # opening request. It never changes HOLD/arming semantics.
        self.operator_command = operator_command if operator_command is not None else command
        self.reason = 'Live conditioned control'
        return True

    def step(self, now):
        if self.armed and now-self.last_valid > self.stale_s:
            self.disarm('Command timeout: hold; Space required')
        if self.armed and self.target is not None:
            # Also guard the servo-target boundary when the measured re-arm seed
            # differs from the held target under gravity or contact preload.
            desired = self.target.copy()
            rates = self.rates.copy()
            if self.force_control.mode == 'adaptive':
                operator = self.operator_command
                release = (operator is not None and operator.valid and operator.left is not None
                           and operator.left <= self.force_control.settings.release_jaw_m)
                if release:
                    # Cancel autonomous inward action at the very next 2 ms step,
                    # without waiting for force/intent filters. References still slew.
                    self.force_control.release(float(np.mean(self.reference[:2])))
                    desired[:2] = min(float(operator.left), float(desired[0]))
                else:
                    desired[:2] = self.force_control.jaw_target
                    if self.force_control.state != 'HUMAN_POSITION_ACQUISITION':
                        rates[:2] = np.minimum(rates[:2], self.force_control.settings.correction_rate_m_s)
                    if self.force_control.inward_ceiling is not None:
                        floor = min(float(np.mean(self.reference[:2])),
                                    max(0.0, float(self.target[0])-self.force_control.settings.correction_m))
                        ceiling = max(floor, self.force_control.inward_ceiling)
                        desired[:2] = np.minimum(desired[:2], ceiling)
                        if self.force_control.inward_ceiling < floor:
                            self.force_control.warning = 'Force/correction limits conflict: human release required'
            limit = rates*self.model.opt.timestep
            self.reference += np.clip(desired-self.reference, -limit, limit)
            self.reference = np.clip(self.reference, self.lower, self.upper)
        self.data.ctrl[self.ids] = self.reference
        solve_time = float(self.data.time)
        mj.mj_step(self.model, self.data)
        self._sense_steps += 1
        if self._sense_steps % 5 == 0:  # 100 Hz sensing; no additional physics solve.
            self.grasp = self.grasp_sensor.read(self.data, solve_time)
            self.grasp_summary = self.grasp.summary()
            operator = self.operator_command if self.armed else None
            self.stability = self.estimator.update(self.grasp,
                operator_jaw=operator.left if operator is not None and operator.valid else None,
                operator_roll=float(self.target[3]) if self.armed and self.target is not None else None)
            applied = float(np.mean(self.reference[:2]))
            self.force_control.observe_limit(self.grasp, applied)
            if self._sense_steps % 10 == 0:  # 50 Hz outer force loop / 100 Hz sensing.
                self.force_control.update(self.grasp, self.stability,
                    float(self.target[0]) if self.target is not None else applied, applied,
                    self.armed and self.target is not None,
                    operator.left if operator is not None and operator.valid else None)
                self.force_control.observe_limit(self.grasp, applied)
            if self._sense_steps % 25 == 0:  # 20 Hz / five-second normal-force history.
                self.force_history.append((solve_time, self.grasp_summary['left']['normal_N'],
                                           self.grasp_summary['right']['normal_N']))

    def snapshot(self):
        return dict(armed=self.armed, status=self.reason, sim_time_s=float(self.data.time),
                    actual=self.data.qpos[self.qids].tolist(), target=self.reference.tolist(),
                    effort=self.data.actuator_force[self.ids].tolist(),
                    grasp=self.grasp_summary, stability=self.stability, grasp_events=list(self.estimator.events),
                    force_history=list(self.force_history), force_control=self.force_control.snapshot())


class PhysicsLoop:
    """Wall-paced fixed-dt stepping independent of inference and GUI cadence."""

    def __init__(self, bridge):
        self.bridge = bridge
        self.lock = threading.RLock()
        self.stop = threading.Event()
        self.error = None
        self.thread = threading.Thread(target=self._run, name='GRIP-physics', daemon=True)
        self.steps = 0
        self.started = None

    def _run(self):
        self.started = time.monotonic()
        deadline = self.started
        try:
            while not self.stop.is_set():
                with self.lock:
                    self.bridge.step(time.monotonic())
                    self.steps += 1
                deadline += self.bridge.model.opt.timestep
                delay = deadline-time.monotonic()
                if delay < -.05:
                    deadline = time.monotonic()  # Report slowdown, avoid a huge catch-up burst.
                elif delay > 0:
                    self.stop.wait(delay)
        except Exception as error:
            self.error = f'{type(error).__name__}: {error}'
            self.stop.set()

    def start(self):
        self.thread.start()

    def close(self):
        self.stop.set()
        if self.thread.ident is not None:
            self.thread.join(timeout=2)
            if self.thread.is_alive():
                raise RuntimeError('Physics thread did not stop')

    def snapshot(self):
        with self.lock:
            snapshot = self.bridge.snapshot()
            elapsed = time.monotonic()-self.started if self.started else 0
            hz = self.steps/elapsed if elapsed > 0 else 0
            snapshot.update(physics_hz=hz, realtime_factor=hz*self.bridge.model.opt.timestep)
            return snapshot


def stop_camera(process, stop, slot):
    stop.set()
    if process.pid is not None:
        process.join(timeout=2)
        if process.is_alive():
            process.terminate()  # Native capture/inference may be uninterruptible.
            process.join(timeout=2)
        if process.is_alive():
            raise RuntimeError('Camera process did not stop')
    slot.close()
    slot.cancel_join_thread()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_options(parser, (TELEOP_PINCH, DEFAULT_LIFT, DEFAULT_ROLL))
    parser.add_argument('--stale-seconds', type=float, default=.25)
    parser.add_argument('--grasp-threshold', action='append', default=[], metavar='NAME=VALUE',
                        help='Override a numeric GraspSettings threshold; repeat as needed')
    parser.add_argument('--grasp-mode', choices=('position', 'adaptive'), default='position')
    parser.add_argument('--force-setting', action='append', default=[], metavar='NAME=VALUE',
                        help='Override a numeric ForceSettings value; repeat as needed')
    args = parser.parse_args()
    if not args.model.is_file():
        parser.error(f'Hand model not found: {args.model}')
    try:
        conditioner = make_conditioner(args)
        grasp_settings = GraspSettings(**{name: float(value) for name, value in
                                         (item.split('=', 1) for item in args.grasp_threshold)})
        force_settings = ForceSettings(**{name: float(value) for name, value in
                                         (item.split('=', 1) for item in args.force_setting)})
        bridge = SimBridge(conditioner.settings, args.stale_seconds, grasp_settings, args.grasp_mode, force_settings)
    except (ValueError, TypeError) as error:
        parser.error(str(error))
    import cv2
    import mujoco.viewer

    ctx = mp.get_context('spawn')
    slot, camera_stop = ctx.Queue(maxsize=1), ctx.Event()
    camera = ctx.Process(target=camera_worker, args=(str(args.model), args.camera, slot, camera_stop), daemon=True)
    physics = PhysicsLoop(bridge)
    session = IntentSession()
    keys = queue.SimpleQueue()
    frame = np.zeros((480, 640, 3), np.uint8)
    image_points = None
    raw = conditioned = Command(False, 'Calibrate 1-5, then Space')
    history, completions = deque(maxlen=600), deque(maxlen=60)
    last_frame = None
    camera_error = None
    interrupted = False
    fps = 0
    last_print = -math.inf
    last_force_display = -math.inf
    force_display, force_history = None, []
    estimate_display = None
    control_display = None
    message = 'Simulation only. Focus either window for keys 1-5 / Space / R / Q.'
    recording = writer = None
    window = 'GRIP H4.3 - webcam teleoperation'
    try:
        if args.csv:
            recording = args.csv.open('x', newline='', encoding='utf-8')
        with mujoco.viewer.launch_passive(bridge.model, bridge.data, key_callback=keys.put) as viewer:
            with viewer.lock():
                viewer.cam.lookat[:] = [0, 0, .12]
                viewer.cam.distance = .55
                viewer.cam.azimuth = 120
                viewer.cam.elevation = -25
            physics.start()
            camera.start()
            while viewer.is_running():
                if physics.error:
                    raise RuntimeError(physics.error)
                now = time.monotonic()
                packet = None
                try:
                    packet = slot.get_nowait()
                except queue.Empty:
                    pass
                if packet is not None:
                    if packet['error']:
                        camera_error = packet['error']
                    elif now-packet['timestamp'] <= args.stale_seconds:
                        interrupted = False
                        frame = packet['frame']
                        image_points = packet['image']
                        last_frame = packet['timestamp']
                        raw = session.update(last_frame, packet['world'], packet['image'], packet['hand'], packet['count'])
                        with physics.lock:
                            if not bridge.armed and not conditioner.needs_rearm:
                                conditioner.reset('Simulation held: Space to re-arm')
                            awaiting_frame = bridge.armed and last_frame < bridge.armed_at
                        if awaiting_frame and raw.valid:
                            conditioned = Command(False, 'Awaiting post-arm camera frame')
                        else:
                            conditioned = conditioner.update(last_frame, raw)
                            if conditioned.valid:
                                conditioned = replace(conditioned, reason='Valid intent; seeded from measured simulation state')
                            with physics.lock:
                                bridge.submit(last_frame, conditioned, time.monotonic(), raw)
                        completions.append(time.monotonic())
                        fps = ((len(completions)-1)/(completions[-1]-completions[0]) if len(completions) > 1 else 0)
                        history.append((last_frame, raw, conditioned))
                        while history and last_frame-history[0][0] > 5:
                            history.popleft()
                        snapshot = physics.snapshot()
                        if recording:
                            row = csv_row(last_frame, raw, conditioned, conditioner.unwrapped_roll, fps)
                            row.update(snapshot_csv(snapshot))
                            if writer is None:
                                writer = csv.DictWriter(recording, fieldnames=row)
                                writer.writeheader()
                            writer.writerow(row)
                stale = last_frame is None or now-last_frame > args.stale_seconds
                if (stale or camera_error or not camera.is_alive()) and not interrupted:
                    interrupted = True
                    reason = camera_error or 'Camera pending/interrupted: hold'
                    # Use the existing invalid-observation path to retain hand lock
                    # and require explicit raw-session recovery, without stale output.
                    session.update(max(now, (session.last_time or 0)+1e-6))
                    session.tracking = reason
                    conditioner.reset(reason)
                    raw = conditioned = Command(False, reason)
                    image_points = None
                    with physics.lock:
                        bridge.disarm(reason)
                    if writer:
                        row = csv_row(now, raw, conditioned, None, 0)
                        row.update(snapshot_csv(physics.snapshot()))
                        writer.writerow(row)
                if stale:
                    fps = 0
                snapshot = physics.snapshot()
                if now-last_force_display >= .05:
                    force_display, force_history = snapshot['grasp'], snapshot['force_history']
                    estimate_display = snapshot['stability']
                    control_display = snapshot['force_control']
                    last_force_display = now
                if not snapshot['armed'] and conditioned.valid:
                    conditioner.reset('Simulation held: Space to re-arm')
                    conditioned = Command(False, conditioner.reason)
                canvas = draw(cv2, frame.copy(), image_points, session, message, conditioned,
                              conditioner, fps, history, title='GRIP H5.3 | RAW yellow / COND green')
                draw_grasp(cv2, canvas, force_display, force_history, frame.shape[1])
                draw_estimate(cv2, canvas, estimate_display)
                force_y = frame.shape[0]+230
                if canvas.shape[0] < force_y+90:
                    canvas = cv2.copyMakeBorder(canvas, 0, force_y+90-canvas.shape[0], 0, 0, cv2.BORDER_CONSTANT)
                draw_force_control(cv2, canvas, control_display, force_y)
                actual = snapshot['actual']
                for i, text in enumerate([
                    f"SIM {'ARMED' if snapshot['armed'] else 'HOLD'} | {snapshot['physics_hz']:.0f} Hz | {snapshot['realtime_factor']:.2f}x",
                    f'Actual jaws {actual[0]*1000:.1f}/{actual[1]*1000:.1f} mm | lift {actual[2]*1000:.1f} mm',
                    f'Actual roll {math.degrees(actual[3]):+.1f} deg | '+snapshot['status']]):
                    cv2.putText(canvas, text, (8, 22+22*i), cv2.FONT_HERSHEY_SIMPLEX, .45, (255, 100, 255), 1)
                cv2.imshow(window, canvas)
                # Passive viewer touches model/data during sync; serialize with stepping.
                with physics.lock:
                    viewer.sync()
                if now-last_print >= 1:
                    print(json.dumps(dict(timestamp_s=now, raw=asdict(raw), conditioned=asdict(conditioned),
                                          camera_fps=fps, **{k: v for k, v in snapshot.items() if k not in ('force_history', 'grasp_events')})), flush=True)
                    last_print = now
                key = cv2.waitKey(10) & 0xFF
                if key != 255:
                    keys.put(key)
                if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                    break
                quit_requested = False
                while not keys.empty():
                    key = keys.get()
                    try:
                        if key in (ord('q'), ord('Q')):
                            quit_requested = True
                        elif key in (ord('a'), ord('A')):
                            with physics.lock:
                                mode = 'adaptive' if bridge.force_control.mode == 'position' else 'position'
                                bridge.set_grasp_mode(mode)
                            message = f'Grasp mode: {mode}; bounded references preserved.'
                        elif key in map(ord, '12345'):
                            session.calibrate(chr(key))
                            conditioner.reset('Calibration changed: Space to arm')
                            with physics.lock:
                                bridge.disarm('Calibration changed')
                            conditioned = Command(False, 'Calibration changed')
                            message = f'Calibration {chr(key)} accepted.'
                        elif key in (ord('r'), ord('R')):
                            session.reset(); conditioner.reset(); history.clear()
                            raw = conditioned = Command(False, 'Reset: recalibrate')
                            with physics.lock:
                                bridge.disarm('Reset: holding reference, not resetting physics')
                        elif key == ord(' '):
                            with physics.lock:
                                active = bridge.armed
                            if active:
                                session.toggle_pause()
                                conditioner.reset('Paused')
                                raw = conditioned = session.command()
                                with physics.lock:
                                    bridge.disarm('Paused')
                            else:
                                if session.paused or session.needs_resume:
                                    session.toggle_pause()
                                if last_frame is None or time.monotonic()-last_frame > args.stale_seconds or not session.command().valid:
                                    raise ValueError('Restore the calibrated hand and a fresh frame before arming')
                                with physics.lock:
                                    seed = bridge.arm(time.monotonic())
                                    conditioner.arm(seed)
                                message = 'Armed from measured simulation state; awaiting fresh sample.'
                    except ValueError as error:
                        message = f'Rejected: {error}'
                if quit_requested:
                    break
    except KeyboardInterrupt:
        pass
    finally:
        try:
            physics.close()
        finally:
            try:
                stop_camera(camera, camera_stop, slot)
            finally:
                if recording:
                    recording.close()
                cv2.destroyAllWindows()


def snapshot_csv(snapshot):
    row = {k: snapshot[k] for k in ('armed', 'status', 'sim_time_s', 'physics_hz', 'realtime_factor')}
    for name, q, target in zip(('left_m', 'right_m', 'lift_m', 'roll_rad'), snapshot['actual'], snapshot['target']):
        row['actual_'+name] = q
        row['servo_target_'+name] = target
    row.update(grasp_csv(snapshot.get('grasp')))
    row.update(estimate_csv(snapshot.get('stability'), snapshot.get('grasp_events', ())))
    row.update(force_csv(snapshot.get('force_control')))
    return row


if __name__ == '__main__':
    main()
