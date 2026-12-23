"""Standalone mirrored webcam intent demo: python -m grip.webcam_demo."""
import argparse
from collections import deque
import csv
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import textwrap
import time

import numpy as np

from .intent import Command, IntentSession, JAW_MAX, LIFT_MAX
from .conditioning import (AxisSettings, IntentConditioner, DEFAULT_PINCH,
                           DEFAULT_LIFT, DEFAULT_ROLL)


def xyz(landmarks):
    return np.array([[p.x, p.y, p.z] for p in landmarks])


def draw(cv2, frame, landmarks, session, message, conditioned=None, conditioner=None,
         fps=0.0, history=(), title='GRIP H4.2 | RAW (yellow) / COND (green)'):
    h, w = frame.shape[:2]
    if landmarks is not None and np.isfinite(landmarks).all():
        xy = [(int(p[0]*w), int(p[1]*h)) for p in landmarks]
        for i, p in enumerate(xy):
            cv2.circle(frame, p, 4, (0, 220, 0), -1)
            cv2.putText(frame, str(i), (p[0]+5, p[1]-5), cv2.FONT_HERSHEY_SIMPLEX,
                        .4, (255, 255, 255), 1)
        for a, b, color in [(4, 8, (0, 255, 255)), (0, 9, (255, 150, 0)), (5, 17, (0, 255, 255))]:
            cv2.line(frame, xy[a], xy[b], color, 2)
    for y in (session.calibration.lower, session.calibration.upper):
        if y is not None:
            cv2.line(frame, (0, int(y*h)), (w, int(y*h)), (150, 150, 150), 1)
    canvas = np.zeros((max(h+245, 800), w+430, 3), np.uint8)
    canvas[:h, :w] = frame
    x = w+12

    def text(line, y, color=(230, 230, 230)):
        cv2.putText(canvas, line, (x, y), cv2.FONT_HERSHEY_SIMPLEX, .47, color, 1)

    raw_color, conditioned_color = (0, 220, 255), (0, 230, 0)

    def number(value, scale=1):
        return 'N/A' if value is None else f'{value*scale:+.2f}'

    def bar(label, raw_value, conditioned_value, maximum, y):
        text(f'{label} mm | R {number(raw_value, 1000)} C {number(conditioned_value, 1000)}', y)
        for offset, value, color in [(8, raw_value, raw_color), (21, conditioned_value, conditioned_color)]:
            cv2.rectangle(canvas, (x, y+offset), (x+390, y+offset+10), (150, 150, 150), 1)
            if value is not None:
                end = x+1+int(388*np.clip(value/maximum, 0, 1))
                cv2.rectangle(canvas, (x+1, y+offset+1), (end, y+offset+9), color, -1)

    command = session.command()
    conditioned = conditioned or Command(False, 'Not armed')
    text(title, 24)
    text(session.tracking, 48)
    text(f'Raw valid: {command.valid} | Conditioned valid: {conditioned.valid}', 72)
    text(f'Re-arm: raw={session.needs_resume} cond={conditioner.needs_rearm if conditioner else True}', 94)
    for i, line in enumerate(textwrap.wrap(conditioned.reason, 50)[:2]):
        text(line, 115+18*i, (0, 160, 255) if not conditioned.valid else conditioned_color)
    sample = session.latest
    text('Pinch distance: ' + ('N/A' if sample is None else f'{sample.pinch_distance*1000:.2f} mm (estimated)'), 158)
    text('Normalized raw pinch: ' + ('N/A' if sample is None else f'{sample.pinch_ratio:.3f}'), 180)
    bar('Pinch / jaw each', command.left, conditioned.left, JAW_MAX, 208)
    bar('Lift', command.lift, conditioned.lift, LIFT_MAX, 263)
    center, radius = (w+210, 366), 48
    cv2.circle(canvas, center, radius, (220, 220, 220), 1)
    cv2.line(canvas, center, (center[0], center[1]-radius), (100, 100, 100), 1)
    for value, color in [(command.roll, raw_color), (conditioned.roll, conditioned_color)]:
        if value is not None:
            tip = (int(center[0]+radius*math.sin(value)), int(center[1]-radius*math.cos(value)))
            cv2.line(canvas, center, tip, color, 2)
    text(f'Roll deg | R {number(command.roll, 180/math.pi)} C {number(conditioned.roll, 180/math.pi)}', 437)
    c = session.calibration
    for i, (key, label, value) in enumerate([('1', 'closed pinch', c.closed), ('2', 'open pinch', c.opened),
                                            ('3', 'neutral roll', c.neutral), ('4', 'lower lift', c.lower), ('5', 'upper lift', c.upper)]):
        status = 'unset' if value is None else ('set' if key == '3' else f'{value:.3f}')
        text(f'{key}: {label}: {status}', 462+20*i)
    text(f'Window: {len(session.history)} | lock: {session.locked_hand or "none"}', 566)
    text(f'FPS: {fps:.1f} | gap limit: {conditioner.max_gap_s if conditioner else .25:g}s', 589)
    if conditioner:
        for i, (name, settings, scale, unit) in enumerate(zip(
                ('Pinch', 'Lift', 'Roll'), conditioner.settings, (1000, 1000, 1), ('mm', 'mm', 'rad'))):
            text(f'{name}: {settings.cutoff_hz:g}Hz db={settings.deadband*scale:.3g}{unit} v={settings.max_rate*scale:g}{unit}/s', 615+21*i)
    for i, line in enumerate(textwrap.wrap(message, 50)[:3]):
        text(line, 699+18*i, raw_color)
    text('1-5: calibrate | R: reset | Q: quit', 770)
    text('Space: arm / pause / resume', 791)

    # Five-second traces, with gaps instead of stale lines during invalidity.
    if history:
        end_time = history[-1][0]
        for index, (name, attr, lower, upper) in enumerate([
                ('Jaw 0..34mm', 'left', 0, JAW_MAX), ('Lift 0..130mm', 'lift', 0, LIFT_MAX),
                ('Roll -pi..pi', 'roll', -math.pi, math.pi)]):
            top, bottom = h+25+index*72, h+82+index*72
            cv2.putText(canvas, name, (5, top+10), cv2.FONT_HERSHEY_SIMPLEX, .4, (220, 220, 220), 1)
            cv2.rectangle(canvas, (115, top), (w-8, bottom), (90, 90, 90), 1)
            for column, color in [(1, raw_color), (2, conditioned_color)]:
                previous = None
                previous_value = None
                for item in history:
                    value = getattr(item[column], attr)
                    if value is None or not item[column].valid:
                        previous = previous_value = None
                        continue
                    point = (int(115+(w-123)*(item[0]-end_time+5)/5),
                             int(bottom-(bottom-top)*(value-lower)/(upper-lower)))
                    if previous is not None and not (attr == 'roll' and abs(value-previous_value) > math.pi):
                        cv2.line(canvas, previous, point, color, 1)
                    previous, previous_value = point, value
    return canvas


def csv_row(timestamp, raw, conditioned, unwrapped_roll, fps):
    row = {'timestamp_s': timestamp, 'processing_fps': fps, 'unwrapped_roll_rad': unwrapped_roll}
    for prefix, command in [('raw', raw), ('conditioned', conditioned)]:
        row.update({f'{prefix}_valid': command.valid, f'{prefix}_reason': command.reason})
        for name, unit in [('left', 'm'), ('right', 'm'), ('lift', 'm'), ('roll', 'rad')]:
            row[f'{prefix}_{name}_{unit}'] = getattr(command, name)
    return row


def add_options(parser, defaults=(DEFAULT_PINCH, DEFAULT_LIFT, DEFAULT_ROLL)):
    """Shared webcam/conditioning CLI; callers may supply milestone defaults."""
    parser.add_argument('--camera', type=int, default=0)
    parser.add_argument('--model', type=Path, default=Path(os.environ.get('TEMP', '.'))/'grip-handtracking'/'hand_landmarker.task')
    parser.add_argument('--cutoffs', nargs=3, type=float, default=[s.cutoff_hz for s in defaults],
                        metavar=('PINCH_HZ', 'LIFT_HZ', 'ROLL_HZ'))
    parser.add_argument('--deadbands', nargs=3, type=float, default=[s.deadband for s in defaults],
                        metavar=('JAW_M', 'LIFT_M', 'ROLL_RAD'))
    parser.add_argument('--slew-rates', nargs=3, type=float, default=[s.max_rate for s in defaults],
                        metavar=('JAW_M_S', 'LIFT_M_S', 'ROLL_RAD_S'))
    parser.add_argument('--max-gap', type=float, default=.25, metavar='SECONDS',
                        help='Conditioner gap limit; the raw H4.1 0.25 s limit still applies')
    parser.add_argument('--csv', type=Path, help='Optional new CSV file; existing files are never overwritten')


def make_conditioner(args):
    settings = [AxisSettings(*v) for v in zip(args.cutoffs, args.deadbands, args.slew_rates)]
    return IntentConditioner(*settings, max_gap_s=args.max_gap)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_options(parser)
    args = parser.parse_args()
    if not args.model.is_file():
        parser.error(f'Hand Landmarker model not found: {args.model}')
    try:
        conditioner = make_conditioner(args)
        settings = conditioner.settings
    except ValueError as error:
        parser.error(str(error))
    import cv2
    import mediapipe as mp
    from mediapipe.tasks.python import vision

    options = vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(args.model)),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,  # Detect ambiguity rather than silently choosing the first hand.
    )
    session = IntentSession()
    cap = cv2.VideoCapture(args.camera)
    timestamp_ms = -1
    last_print = -math.inf
    last_conditioned = None  # Demo re-arm reference only; never issued during invalidity.
    history = deque(maxlen=600)
    completion_times = deque()
    recording = None
    writer = None
    message = 'Hold each pose for 0.6 s, then press its calibration key.'
    try:
        if args.csv:
            recording = args.csv.open('x', newline='', encoding='utf-8')
            invalid = Command(False, 'Not armed')
            writer = csv.DictWriter(recording, fieldnames=csv_row(0, invalid, invalid, None, 0))
            writer.writeheader()
        print('Untuned H4.2 settings:', settings, '| max gap:', args.max_gap)
        if not cap.isOpened():
            raise RuntimeError(f'Cannot open camera {args.camera}')
        with vision.HandLandmarker.create_from_options(options) as detector:
            while True:
                ok, frame = cap.read()
                if not ok:
                    conditioner.reset('Camera read failed')
                    if writer:
                        invalid = Command(False, 'Camera read failed')
                        writer.writerow(csv_row(time.monotonic_ns()/1e9, invalid, invalid, None, 0))
                    print(json.dumps(dict(valid=False, reason='Camera read failed', left=None, right=None, lift=None, roll=None)))
                    break
                frame = cv2.flip(frame, 1)  # Same mirror BEFORE inference as the validated scripts.
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                timestamp_ms = max(timestamp_ms+1, time.monotonic_ns()//1_000_000)
                result = detector.detect_for_video(image, timestamp_ms)
                n = len(result.hand_landmarks)
                image_points = None
                if n == 1 and len(result.hand_world_landmarks) == 1 and result.handedness and result.handedness[0]:
                    image_points = xyz(result.hand_landmarks[0])
                    session.update(timestamp_ms/1000, xyz(result.hand_world_landmarks[0]), image_points,
                                   result.handedness[0][0].category_name, n)
                else:
                    session.update(timestamp_ms/1000, hand_count=n)
                raw = session.command()
                conditioned = conditioner.update(timestamp_ms/1000, raw)
                if conditioned.valid:
                    last_conditioned = conditioned
                now = time.perf_counter()
                completion_times.append(now)
                while len(completion_times) > 2 and now-completion_times[0] > 2:
                    completion_times.popleft()
                fps = ((len(completion_times)-1)/(now-completion_times[0])
                       if len(completion_times) > 1 and now > completion_times[0] else 0.0)
                history.append((timestamp_ms/1000, raw, conditioned))
                while history and timestamp_ms/1000-history[0][0] > 5:
                    history.popleft()
                if writer:
                    writer.writerow(csv_row(timestamp_ms/1000, raw, conditioned, conditioner.unwrapped_roll, fps))
                # JSON null means invalid/unavailable; numeric zero can be a valid command.
                if timestamp_ms/1000-last_print >= .5:
                    print(json.dumps(dict(timestamp_s=timestamp_ms/1000, **asdict(raw),
                                          conditioned=asdict(conditioned), processing_fps=fps)), flush=True)
                    last_print = timestamp_ms/1000
                cv2.imshow('GRIP H4.2 - intent conditioning', draw(cv2, frame, image_points, session, message,
                           conditioned, conditioner, fps, history))
                key = cv2.waitKey(1) & 0xFF
                if key in (ord('q'), ord('Q')):
                    break
                try:
                    if key in map(ord, '12345'):
                        session.calibrate(chr(key))
                        conditioner.reset('Calibration changed: Space to arm')
                        message = f'Calibration {chr(key)} accepted. Space to arm when all five are set.'
                    elif key in (ord('r'), ord('R')):
                        session.reset()
                        conditioner.reset()
                        history.clear()
                        message = 'Calibration and hand lock reset.'
                    elif key == ord(' '):
                        if session.paused or session.needs_resume:
                            session.toggle_pause()
                        elif not (conditioner.needs_rearm and session.command().valid):
                            session.toggle_pause()
                        if session.paused:
                            conditioner.reset('Paused')
                            message = 'Paused; no valid commands.'
                        elif session.command().valid:
                            conditioner.arm(last_conditioned or session.command())
                            message = 'Armed with demo reference, NOT actual robot state.'
                        else:
                            message = 'Complete calibration before arming conditioned output.'
                except ValueError as error:
                    message = f'Rejected; calibration preserved: {error}'
    finally:
        if recording:
            recording.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
