"""Raw H4.1 intent mapping, adapted from the manually validated hand/roll tests.

No camera, filtering, actuator connection or persistent calibration lives here.
"""
from collections import deque
from dataclasses import dataclass, replace
import math

import numpy as np
from scipy.spatial.transform import Rotation

JAW_MAX = 0.034
LIFT_MAX = 0.130
WINDOW_S = 0.6
MIN_SAMPLES = 8
MIN_WINDOW_SPAN_S = 0.25
MAX_GAP_S = 0.25
MIN_PINCH_SPAN = 0.10
MIN_LIFT_SPAN = 0.10


def points_array(points):
    p = np.asarray(points, dtype=float)
    if p.shape != (21, 3) or not np.isfinite(p).all():
        raise ValueError('Expected 21 finite XYZ landmarks')
    return p


def unit(vector):
    length = np.linalg.norm(vector)
    if not math.isfinite(length) or length < 1e-8:
        raise ValueError('Degenerate palm vector')
    return vector / length


def palm_rotation(points):
    p = points_array(points)
    z = unit(p[9] - p[0])
    y = unit(np.cross(z, p[17] - p[5]))
    x = unit(np.cross(y, z))
    return Rotation.from_matrix(np.column_stack([x, y, z]))


def extract_roll(reference, current):
    """Local-Z twist of reference^-1 * current, wrapped to [-pi, pi).

    A 180-degree pure swing about a transverse axis has undefined twist.
    """
    q = (reference.inv() * current).as_quat()  # SciPy: x, y, z, w
    norm = math.hypot(q[2], q[3])
    if not math.isfinite(norm) or norm < 1e-8:
        return None
    angle = 2 * math.atan2(q[2]/norm, q[3]/norm)
    wrapped = (angle + math.pi) % (2*math.pi) - math.pi
    # Roundoff at the branch cut must not make q and -q disagree at exactly pi.
    return -math.pi if abs(abs(wrapped)-math.pi) < 1e-12 else wrapped


@dataclass(frozen=True)
class Observation:
    timestamp: float
    hand: str
    pinch_distance: float
    pinch_ratio: float
    wrist_y: float
    rotation: Rotation


def observe(timestamp, world, image, hand):
    if not math.isfinite(timestamp) or hand not in ('Left', 'Right'):
        raise ValueError('Invalid timestamp or handedness')
    p, image = points_array(world), points_array(image)
    scale = np.linalg.norm(p[0]-p[9])
    if not math.isfinite(scale) or scale < 1e-6:
        raise ValueError('Wrist-to-middle-MCP distance is too small')
    distance = float(np.linalg.norm(p[4]-p[8]))
    if not math.isfinite(distance):
        raise ValueError('Invalid pinch distance')
    return Observation(timestamp, hand, distance, distance/scale,
                       float(image[0, 1]), palm_rotation(p))


@dataclass(frozen=True)
class Command:
    valid: bool
    reason: str
    left: float | None = None
    right: float | None = None
    lift: float | None = None
    roll: float | None = None


@dataclass(frozen=True)
class Calibration:
    closed: float | None = None
    opened: float | None = None
    neutral: Rotation | None = None
    lower: float | None = None
    upper: float | None = None

    def __post_init__(self):
        for v in (self.closed, self.opened):
            if v is not None and (not math.isfinite(v) or v < 0):
                raise ValueError('Pinch endpoints must be finite and nonnegative')
        for v in (self.lower, self.upper):
            if v is not None and (not math.isfinite(v) or not 0 <= v <= 1):
                raise ValueError('Lift endpoints must be inside the image')
        if self.closed is not None and self.opened is not None:
            if self.opened-self.closed+1e-12 < MIN_PINCH_SPAN:
                raise ValueError('Open pinch must exceed closed by at least 0.10')
        if self.lower is not None and self.upper is not None:
            if self.lower-self.upper+1e-12 < MIN_LIFT_SPAN:
                raise ValueError('Upper lift position must be at least 0.10 above lower')
        if self.neutral is not None:
            if not isinstance(self.neutral, Rotation) or self.neutral.as_quat().shape != (4,):
                raise ValueError('Neutral must be a single rotation')

    def capture(self, key, samples):
        """Return a new calibration; validation failure leaves the old one intact."""
        if len(samples) < MIN_SAMPLES:
            raise ValueError('Hold steady: need at least 8 valid samples')
        times = np.array([s.timestamp for s in samples])
        if (not np.isfinite(times).all() or np.any(np.diff(times) <= 0)
                or times[-1]-times[0] < MIN_WINDOW_SPAN_S
                or times[-1]-times[0] > WINDOW_S+1e-9
                or np.max(np.diff(times)) > MAX_GAP_S
                or len({s.hand for s in samples}) != 1):
            raise ValueError('Need one hand and a continuous 0.25-0.60 s window')
        if key in ('1', '2'):
            value = float(np.mean([s.pinch_ratio for s in samples]))
            return replace(self, **{('closed' if key == '1' else 'opened'): value})
        if key == '3':
            mean = Rotation.concatenate([s.rotation for s in samples]).mean()
            return replace(self, neutral=mean)
        if key in ('4', '5'):
            value = float(np.mean([s.wrist_y for s in samples]))
            return replace(self, **{('lower' if key == '4' else 'upper'): value})
        raise ValueError('Unknown calibration key')

    def command(self, sample):
        if sample is None:
            return Command(False, 'No valid measurement')
        if any(v is None for v in (self.closed, self.opened, self.neutral, self.lower, self.upper)):
            return Command(False, 'Complete calibration 1-5')
        if not all(math.isfinite(v) for v in (sample.pinch_ratio, sample.wrist_y)) or sample.pinch_ratio < 0:
            return Command(False, 'Invalid measurement')
        roll = extract_roll(self.neutral, sample.rotation)
        if roll is None:
            return Command(False, 'Undefined twist at transverse 180-degree swing')
        jaw = JAW_MAX*float(np.clip((self.opened-sample.pinch_ratio)/(self.opened-self.closed), 0, 1))
        lift = LIFT_MAX*float(np.clip((self.lower-sample.wrist_y)/(self.lower-self.upper), 0, 1))
        return Command(True, 'Valid raw command', jaw, jaw, lift, roll)


class IntentSession:
    """Single-hand calibration and explicit invalid/pause/re-arm state."""

    def __init__(self):
        self.last_time = None
        self.reset()

    def reset(self):
        self.calibration = Calibration()
        self.history = deque()
        self.latest = None
        self.locked_hand = None
        self.paused = False
        self.needs_resume = False
        self.tracking = 'Waiting for one hand'

    def update(self, timestamp, world=None, image=None, hand=None, hand_count=0):
        try:
            if (not math.isfinite(timestamp)
                    or (self.last_time is not None and timestamp <= self.last_time)):
                raise ValueError('Timestamp must increase monotonically')
            if self.last_time is not None and timestamp-self.last_time > MAX_GAP_S:
                self.history.clear()
                if self.locked_hand:
                    self.needs_resume = True
            self.last_time = timestamp
            if hand_count != 1:
                raise ValueError('No hand' if hand_count == 0 else 'Multiple hands: use only one')
            if self.locked_hand and hand != self.locked_hand:
                raise ValueError(f'Wrong hand: session locked to {self.locked_hand}')
            sample = observe(timestamp, world, image, hand)
            if self.latest is not None and sample.hand != self.latest.hand:
                self.history.clear()
            self.latest = sample
            self.tracking = f'Tracking {hand}'
            if not self.paused and not self.needs_resume:
                self.history.append(sample)
                while self.history and timestamp-self.history[0].timestamp > WINDOW_S:
                    self.history.popleft()
        except (ValueError, TypeError, OverflowError) as error:
            self.latest = None
            self.history.clear()
            self.tracking = str(error)
            if self.locked_hand:
                self.needs_resume = True
        return self.command()

    def calibrate(self, key):
        if self.latest is None or self.paused or self.needs_resume:
            raise ValueError('Calibration requires active tracking; Space to re-arm')
        candidate = self.calibration.capture(key, list(self.history))
        self.calibration = candidate
        self.locked_hand = self.latest.hand

    def toggle_pause(self):
        if self.paused or self.needs_resume:
            if self.latest is None:
                raise ValueError('Restore the same single hand before resuming')
            self.paused = self.needs_resume = False
        else:
            self.paused = True
        self.history.clear()

    def command(self):
        if self.needs_resume:
            return Command(False, 'Tracking interrupted: restore hand, then Space')
        if self.paused:
            return Command(False, 'Paused')
        return self.calibration.command(self.latest)
