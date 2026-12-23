"""H4.2 command conditioning. No camera, automatic re-arm or robot connection."""
from dataclasses import dataclass
import math

import numpy as np

from .intent import Command, JAW_MAX, LIFT_MAX, MAX_GAP_S


@dataclass(frozen=True)
class AxisSettings:
    cutoff_hz: float
    deadband: float  # Output units: metres for jaw/lift, radians for roll.
    max_rate: float  # Output units per second.

    def __post_init__(self):
        if (not all(math.isfinite(v) for v in (self.cutoff_hz, self.deadband, self.max_rate))
                or self.cutoff_hz <= 0 or self.deadband < 0 or self.max_rate <= 0):
            raise ValueError('Cutoff and slew rate must be positive; deadband nonnegative; all finite')


# Provisional, untuned defaults, not measured optimal settings or motor ratings.
DEFAULT_PINCH = AxisSettings(3.0, .0003, .020)
DEFAULT_LIFT = AxisSettings(2.0, .001, .050)
DEFAULT_ROLL = AxisSettings(2.0, math.radians(1), .8)
LOWER = np.array([0.0, 0.0, -math.pi])
UPPER = np.array([JAW_MAX, LIFT_MAX, math.pi])


def shortest_arc(angle):
    return (angle+math.pi) % (2*math.pi)-math.pi


def values(command):
    """Validate before clipping; asymmetric jaws are a contract error, not averaged."""
    if not isinstance(command, Command):
        raise ValueError('Expected a raw Command')
    if not command.valid:
        raise ValueError(command.reason)
    try:
        v = np.array([command.left, command.lift, command.roll], dtype=float)
        right = float(command.right)
    except (TypeError, ValueError):
        raise ValueError('Missing command values') from None
    if not np.isfinite(v).all() or not math.isfinite(right):
        raise ValueError('Nonfinite or missing command values')
    if not math.isclose(v[0], right, rel_tol=0, abs_tol=1e-12):
        raise ValueError('Expected symmetric jaw commands')
    return v


class IntentConditioner:
    """Explicitly armed LPF -> output deadband -> slew limit -> actuator bounds.

    Deadband holds the previous output when the LPF-to-output error is <= its
    width. Outside it, use the full error (no subtraction); the LPF keeps evolving.
    Roll is unwrapped from consecutive raw angles; its target saturates at +/-pi
    BEFORE filtering, so extra human turns do not imply continuous wrist turns.
    """

    def __init__(self, pinch=DEFAULT_PINCH, lift=DEFAULT_LIFT, roll=DEFAULT_ROLL,
                 max_gap_s=MAX_GAP_S):
        if not math.isfinite(max_gap_s) or max_gap_s <= 0:
            raise ValueError('Maximum frame gap must be positive and finite')
        self.settings = (pinch, lift, roll)
        self.max_gap_s = max_gap_s
        self._clock = None  # Retained only to reject clock reversal across resets.
        self.reset()

    def reset(self, reason='Space to arm conditioned output'):
        self.needs_rearm = True
        self.reason = reason
        self._time = None
        self._filtered = self._output = self._seed = None
        self._previous_roll = self.unwrapped_roll = None

    def arm(self, seed):
        """Explicit reference seed; H4.3 must synchronize it to actual robot state.

        The webcam-only demo uses its last valid output, or raw input on first
        arming. Nothing is emitted here; a fresh valid observation is still needed.
        """
        seed_values = np.clip(values(seed), LOWER, UPPER)
        self.reset()
        self._seed = seed_values
        self.needs_rearm = False

    def _invalid(self, reason):
        self.reset(reason)
        return Command(False, reason)

    def update(self, timestamp, raw):
        try:
            if not math.isfinite(timestamp):
                return self._invalid('Nonfinite timestamp: manual re-arm required')
        except TypeError:
            return self._invalid('Invalid timestamp: manual re-arm required')
        if self._clock is not None and timestamp <= self._clock:
            return self._invalid('Duplicate/non-monotonic timestamp: manual re-arm required')
        gap = None if self._clock is None else timestamp-self._clock
        self._clock = timestamp
        if gap is not None and gap > self.max_gap_s:
            return self._invalid('Excessive frame gap: manual re-arm required')
        try:
            target = values(raw)
        except ValueError as error:
            return self._invalid(f'{error}; conditioned output disarmed')
        if self.needs_rearm:
            return Command(False, self.reason)

        if self._time is None:
            # Establish a new branch nearest the explicit reference, not a prior
            # filter trajectory. There is no dt spanning the invalid interval.
            self._output = self._seed.copy()
            self._filtered = self._seed.copy()
            self.unwrapped_roll = float(self._seed[2]+shortest_arc(target[2]-self._seed[2]))
        else:
            dt = timestamp-self._time
            self.unwrapped_roll += shortest_arc(target[2]-self._previous_roll)
            target[2] = self.unwrapped_roll
            target = np.clip(target, LOWER, UPPER)
            alpha = np.array([-math.expm1(-2*math.pi*s.cutoff_hz*dt) for s in self.settings])
            self._filtered += alpha*(target-self._filtered)
            error = self._filtered-self._output
            deadbands = np.array([s.deadband for s in self.settings])
            rates = np.array([s.max_rate for s in self.settings])
            error = np.where(np.abs(error) <= deadbands, 0.0, error)
            self._output = np.clip(self._output+np.clip(error, -rates*dt, rates*dt), LOWER, UPPER)
        self._previous_roll = float(raw.roll)
        self._time = timestamp
        jaw, lift, roll = (float(v) for v in self._output)
        return Command(True, 'Valid conditioned intent (not robot-synchronized)', jaw, jaw, lift, roll)
