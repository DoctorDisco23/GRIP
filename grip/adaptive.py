"""H5.3 cascaded force feedback using contact sensing only, never object state."""
from dataclasses import dataclass, fields
import math

import numpy as np

from .intent import JAW_MAX


@dataclass(frozen=True)
class ForceSettings:
    gain_m_N_s: float = .004
    stiffness_N_m: float = 976.0  # Measured local target-to-normal-load slope.
    period_s: float = .020
    filter_hz: float = 5.0
    deadband_N: float = .10
    safety_factor: float = 1.6
    retention_floor_N: float = 2.2
    acquisition_floor_N: float = 2.5
    acquisition_boost_s: float = .30
    contact_min_N: float = .25
    acquire_s: float = .12
    max_normal_N: float = 8.0
    headroom_N: float = .25
    correction_m: float = .014
    correction_rate_m_s: float = .012
    load_memory_s: float = 2.0
    min_friction: float = .01
    release_jaw_m: float = .018
    intervention_N: float = 1.0
    intervention_s: float = .60
    intervention_reset_s: float = .50
    max_gap_s: float = .10

    def __post_init__(self):
        if any(not math.isfinite(getattr(self, f.name)) or getattr(self, f.name) <= 0 for f in fields(self)):
            raise ValueError('Force settings must be positive finite values')
        if not (self.safety_factor >= 1 and self.contact_min_N < self.retention_floor_N
                <= self.acquisition_floor_N < self.max_normal_N-self.headroom_N
                and self.correction_m <= JAW_MAX and self.release_jaw_m < JAW_MAX
                and self.period_s <= self.max_gap_s):
            raise ValueError('Invalid force limits/floors or timing')


def pad_load(points, min_friction):
    """Equivalent needed normal load from the actual anisotropic sliding ellipse.

    sum hypot(t1/mu1,t2/mu2), not |net tangent|/assumed mu. No cancellation.
    Tiny coefficients are bounded for arithmetic and separately flagged.
    """
    normal = tangent = equivalent = 0.0
    minimum_mu = math.inf
    unreliable = False
    for p in points:
        if any(not math.isfinite(v) or v < 0 for v in (p.normal_N, p.tangent_N, *p.friction)):
            raise ValueError('Invalid contact load/friction')
        mu = np.asarray(p.friction)
        components = np.asarray(p.wrench_contact[1:3])
        if not np.isfinite(components).all():
            raise ValueError('Invalid tangential force')
        normal += p.normal_N
        tangent += p.tangent_N
        minimum_mu = min(minimum_mu, *p.friction)
        unreliable |= bool(np.any(mu < min_friction))
        equivalent += float(np.linalg.norm(components/np.maximum(mu, min_friction)))
    effective_mu = tangent/equivalent if equivalent > 1e-9 else minimum_mu
    return normal, tangent, effective_mu, unreliable


class AdaptiveGrip:
    """Bounded incremental reference control; applied reference is anti-windup state.

    The controller never reads model mass, object pose/velocity or truth labels.
    Contacts/friction are idealized simulator sensing inputs, not real tactile data.
    """

    def __init__(self, mode='position', settings=None):
        self.settings = settings or ForceSettings()
        if mode not in ('position', 'adaptive'):
            raise ValueError('Grasp mode must be position or adaptive')
        self.mode = mode
        self._clock = None
        self.reset(0.0, 'WAITING')

    def reset(self, applied, state='WAITING'):
        measured = getattr(self, 'measured', [0.0, 0.0])
        violation = getattr(self, 'violation', False)
        self.jaw_target = float(applied)
        self.state = state
        self._acquired = False
        self._both_since = self._acquired_at = None
        self._filtered = None
        self._load_envelope = np.zeros(2)
        self._last_update = None
        self._intervention_until = -math.inf
        self._intervention_used = False
        self._quiet_since = None
        self.inward_ceiling = None
        self.measured = measured  # Do not fabricate zero load during release/HOLD.
        self.target_N = self.requested_N = None
        self.correction = 0.0
        self.flags = []
        self.warning = ''
        self.intervention = False
        self.violation = violation

    def set_mode(self, mode, applied):
        if mode not in ('position', 'adaptive'):
            raise ValueError('Unknown grasp mode')
        self.mode = mode
        self.reset(applied, 'MODE_TRANSITION')

    def release(self, applied):
        self.reset(applied, 'HUMAN_RELEASE')

    def observe_limit(self, measurement, applied):
        """100 Hz unfiltered force guard; finite-stiffness predictor is local only."""
        try:
            normal = [sum(p.normal_N for p in pts) for pts in (measurement.left_points, measurement.right_points)]
            if not all(math.isfinite(v) and v >= 0 for v in normal):
                raise ValueError('Invalid normal forces')
            self.measured = normal
            self.violation = max(normal) > self.settings.max_normal_N+1e-6
            work_limit = self.settings.max_normal_N-self.settings.headroom_N
            self.inward_ceiling = (applied+(work_limit-max(normal))/self.settings.stiffness_N_m
                                   if max(normal) >= self.settings.contact_min_N else None)
            if self.violation and self.state == 'HOLD':
                self.warning = 'Force above limit during HOLD; autonomous unloading prohibited'
            return True
        except (AttributeError, ValueError, TypeError):
            self.inward_ceiling = applied
            return False

    def update(self, measurement, estimate, base_jaw, applied, enabled, operator_jaw=None):
        s = self.settings
        if not enabled:
            self.reset(applied, 'HOLD')
            return self.jaw_target
        if operator_jaw is not None and operator_jaw <= s.release_jaw_m:
            self.release(applied)
            return self.jaw_target
        if measurement is None or estimate is None or not estimate['valid']:
            self.reset(applied, 'INVALID_MEASUREMENT')
            self.warning = 'Force feedback unavailable: holding jaw reference'
            return self.jaw_target
        t = measurement.solution_time_s
        if not math.isfinite(t) or (self._clock is not None and t <= self._clock):
            self.reset(applied, 'INVALID_TIME')
            return self.jaw_target
        self._clock = t
        dt = t-self._last_update if self._last_update is not None else s.period_s
        if dt > s.max_gap_s:
            self.reset(applied, 'MEASUREMENT_GAP')
            self._last_update = t
            return self.jaw_target
        if self._last_update is not None and dt < s.period_s-1e-9:
            return self.jaw_target
        self._last_update = t
        self.flags, self.warning = [], ''
        self.intervention = False  # Flag only an applied force-goal boost, not a frozen episode.
        try:
            loads = [pad_load(pts, s.min_friction) for pts in (measurement.left_points, measurement.right_points)]
        except (ValueError, TypeError):
            self.reset(applied, 'INVALID_MEASUREMENT')
            return self.jaw_target
        self.observe_limit(measurement, applied)
        normals = np.array([p[0] for p in loads])
        tangents = np.array([p[1] for p in loads])
        mus = np.array([p[2] for p in loads])
        self._filtered = normals.copy() if self._filtered is None else self._filtered+(-math.expm1(-2*math.pi*s.filter_hz*dt))*(normals-self._filtered)
        self._load_envelope = np.maximum(tangents, self._load_envelope*math.exp(-dt/s.load_memory_s))
        request = s.safety_factor*self._load_envelope/np.maximum(mus, s.min_friction)
        self.requested_N = max(s.retention_floor_N, float(max(request)))
        if any(p[3] for p in loads):
            self.warning = 'Near-zero friction: retention cannot be verified'
        if self.mode == 'position':
            self.state = 'POSITION'
            self.jaw_target = float(base_jaw)
            self.correction = 0.0
            self.target_N = None
            return self.jaw_target
        both = bool(np.all(normals >= s.contact_min_N))
        if estimate['state'] == 'LOST' and self._acquired:
            self._acquired = False
            self.state = 'REGRASP_REQUIRED'
        if self.state == 'REGRASP_REQUIRED':
            self.jaw_target = applied
            self.target_N = None
            self.correction = applied-base_jaw
            self.warning = 'Grasp lost: release/regrasp; no blind force escalation'
            return self.jaw_target
        if not self._acquired:
            self._both_since = (t if self._both_since is None else self._both_since) if both else None
            if (self._both_since is not None and t-self._both_since >= s.acquire_s
                    and estimate['state'] in ('BILATERAL', 'STABLE', 'MARGINAL', 'SUSPECTED_SLIP')):
                self._acquired, self._acquired_at = True, t
            else:
                self.state = 'ACQUIRING' if both else 'HUMAN_POSITION_ACQUISITION'
                # Once both contacts exist, hold their current preload while
                # qualifying. In free/unilateral contact only human closure acts.
                self.jaw_target = float(applied if both else base_jaw)
                self.target_N = s.acquisition_floor_N
                return self.jaw_target
        if not both:
            self.state = 'UNILATERAL_HOLD'
            self.jaw_target = applied
            self.target_N = None
            self.correction = applied-base_jaw
            self.warning = 'Bilateral contact interrupted: autonomous compression frozen'
            return self.jaw_target
        floor = s.acquisition_floor_N if t-self._acquired_at < s.acquisition_boost_s else s.retention_floor_N
        request = max(floor, self.requested_N)
        risk = (estimate['state'] == 'SUSPECTED_SLIP'
                or (estimate['state'] == 'MARGINAL' and (estimate['max_utilization'] or 0) >= .8))
        if risk and not self._intervention_used:
            self._intervention_until = t+s.intervention_s
            self._intervention_used = True
        if estimate['state'] == 'STABLE' and (estimate['max_utilization'] or 0) < .6:
            self._quiet_since = t if self._quiet_since is None else self._quiet_since
            if t-self._quiet_since >= s.intervention_reset_s:
                self._intervention_used = False
        else:
            self._quiet_since = None
        self.intervention = t < self._intervention_until
        if self.intervention:
            request += s.intervention_N
        self.requested_N = request
        work_limit = s.max_normal_N-s.headroom_N
        self.target_N = min(request, work_limit)
        if request > work_limit:
            self.flags.append('force_limit')
            self.warning = 'Requested force exceeds limit; retention is not assured'
        error = self.target_N-float(min(self._filtered))
        if abs(error) <= s.deadband_N:
            error = 0.0
        increment = s.gain_m_N_s*error*dt
        rate_limit = s.correction_rate_m_s*dt
        if abs(increment) > rate_limit:
            self.flags.append('rate_limit')
        increment = float(np.clip(increment, -rate_limit, rate_limit))
        desired = applied+increment  # Applied state, not an unapplied integral: anti-windup.
        lower, upper = max(0, base_jaw-s.correction_m), min(JAW_MAX, base_jaw+s.correction_m)
        bounded = float(np.clip(desired, lower, upper))
        if bounded != desired:
            self.flags.append('correction_or_position_limit')
            self.warning = 'Jaw/correction bound prevents requested force; retention unverified'
        desired = applied+float(np.clip(bounded-applied, -rate_limit, rate_limit))
        if self.inward_ceiling is not None:
            desired = min(desired, self.inward_ceiling)
        # Do not move farther outside a correction envelope inherited at a
        # mode/command change, even if force and correction bounds conflict.
        envelope_low, envelope_high = min(applied, lower), max(applied, upper)
        if desired < envelope_low:
            self.flags.append('force_vs_correction_conflict')
            self.warning = 'Force/correction limits conflict: release or change command'
        desired = float(np.clip(desired, envelope_low, envelope_high))
        desired = applied+float(np.clip(desired-applied, -rate_limit, rate_limit))
        self.jaw_target = float(np.clip(desired, 0, JAW_MAX))
        self.correction = self.jaw_target-base_jaw
        if self.violation and 'force_vs_correction_conflict' not in self.flags:
            self.warning = 'Measured force above permissible limit: bounded unloading'
        self.state = 'REGULATING' if not self.flags else 'LIMITED'
        return self.jaw_target

    def snapshot(self):
        return dict(mode=self.mode, state=self.state, measured_N=list(self.measured),
                    filtered_N=self._filtered.tolist() if self._filtered is not None else None,
                    target_N=self.target_N, requested_N=self.requested_N, correction_m=self.correction,
                    jaw_target_m=self.jaw_target, saturated=bool(self.flags), limits=list(self.flags),
                    intervention=self.intervention, force_violation=self.violation, warning=self.warning)


def force_csv(snapshot):
    row = {}
    for key in ('mode', 'state', 'target_N', 'requested_N', 'correction_m', 'jaw_target_m',
                'saturated', 'intervention', 'force_violation', 'warning'):
        row['force_control_'+key] = snapshot[key] if snapshot else None
    row['force_control_limits'] = '|'.join(snapshot['limits']) if snapshot else None
    for i, side in enumerate(('left', 'right')):
        row['force_control_filtered_'+side+'_N'] = (snapshot['filtered_N'][i]
            if snapshot and snapshot['filtered_N'] is not None else None)
    return row


def draw_force_control(cv2, canvas, snapshot, top=708):
    cv2.rectangle(canvas, (4, top), (420, top+88), (12, 12, 12), -1)
    if not snapshot:
        lines = ['H5.3: waiting']
    else:
        target = '--' if snapshot['target_N'] is None else f"{snapshot['target_N']:.2f}"
        lines = [f"H5.3 {snapshot['mode'].upper()} | {snapshot['state']}",
                 f"N L/R {snapshot['measured_N'][0]:.2f}/{snapshot['measured_N'][1]:.2f} -> {target} N each",
                 f"dq {1000*snapshot['correction_m']:+.2f}mm SAT {snapshot['saturated']} BOOST {snapshot['intervention']}",
                 snapshot['warning'][:58] if snapshot['warning'] else 'A: toggle mode | human opening overrides adaptive']
    for i, line in enumerate(lines):
        cv2.putText(canvas, line, (9, top+17+21*i), cv2.FONT_HERSHEY_SIMPLEX, .40,
                    (0, 120, 255) if snapshot and snapshot['warning'] else (180, 230, 180), 1)
