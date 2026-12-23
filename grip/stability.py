"""H5.2 observational grasp estimate; never changes commands or physics."""
from collections import deque
from dataclasses import dataclass, fields
import json
import math


@dataclass(frozen=True)
class GraspSettings:
    contact_on_N: float = .10
    contact_off_N: float = .05
    point_min_N: float = .02
    stable_on_N: float = 2.0
    weak_on_N: float = 1.5
    usage_on: float = .80
    usage_off: float = .65
    slip_speed_on_m_s: float = .002
    slip_speed_off_m_s: float = .0005
    contact_persist_s: float = .06
    acquire_s: float = .08
    stable_persist_s: float = .30
    marginal_persist_s: float = .08
    slip_persist_s: float = .08
    slip_evidence_gap_s: float = .03
    loss_persist_s: float = .12
    recover_s: float = .30
    history_s: float = .50
    load_drop_fraction: float = .30
    release_jaw_m: float = .018
    release_memory_s: float = .50
    rotation_rate_rad_s: float = .10
    rotation_memory_s: float = .20
    max_gap_s: float = .10

    def __post_init__(self):
        if any(not math.isfinite(getattr(self, f.name)) or getattr(self, f.name) <= 0 for f in fields(self)):
            raise ValueError('Grasp thresholds must be positive finite numbers')
        if not (self.point_min_N < self.contact_off_N < self.contact_on_N < self.weak_on_N < self.stable_on_N
                and 0 < self.usage_off < self.usage_on <= 1
                and self.slip_speed_off_m_s < self.slip_speed_on_m_s
                and 0 < self.load_drop_fraction < 1 and self.release_jaw_m < .034):
            raise ValueError('Invalid grasp threshold ordering/range')


def evidence(measurement, point_min_N):
    """Retain worst loaded-point usage, but avoid near-zero-load ratios.

    Scalar reserve is sum(min(mu1,mu2)*N - |T|): conservative for anisotropy,
    exact directional sliding budget for the existing isotropic contacts.
    Motion is the larger pad's load-weighted mean of point SPEEDS, not a vector
    mean that could cancel rotational slip.
    """
    normals, speeds, usages, reserves = [], [], [], []
    for points in (measurement.left_points, measurement.right_points):
        for p in points:
            if (any(not math.isfinite(v) or v < 0 for v in
                    (p.normal_N, p.tangent_N, p.tangent_speed_m_s, *p.friction))
                    or (p.utilization is not None and not math.isfinite(p.utilization))):
                raise ValueError('Nonfinite/invalid per-contact evidence')
        normals.append(sum(p.normal_N for p in points))
        loaded = [p for p in points if p.normal_N >= point_min_N]
        total = sum(p.normal_N for p in loaded)
        speeds.append(sum(p.normal_N*p.tangent_speed_m_s for p in loaded)/total if total else None)
        usages.extend(p.utilization for p in loaded if p.utilization is not None)
        reserves.extend(min(p.friction)*p.normal_N-p.tangent_N for p in loaded)
    usage = max(usages, default=None)
    return dict(normals=normals, speed=max((v for v in speeds if v is not None), default=None),
                usage=usage, reserve_fraction=1-usage if usage is not None else None,
                reserve_N=sum(reserves) if reserves else None)


class GraspEstimator:
    def __init__(self, settings=None):
        self.settings = settings or GraspSettings()
        self.state = 'FREE'
        self.state_since = 0.0
        self._clock = None
        self._contacts = [False, False]
        self._risk = self._moving = self._expect_grasp = False
        self._both_since = self._missing_since = self._slip_since = None
        self._slip_exposure = 0.0
        self._last_slip_evidence = None
        self._previous_slip = False
        self._candidate = self._candidate_since = None
        self._release_until = self._rotation_until = -math.inf
        self._previous_roll = None
        self._previous_jaw = None
        self._open_requested = False
        self._loads = deque()
        self.event_id = 0
        self.last_event = None
        self.events = deque(maxlen=20)

    def _clear_timers(self):
        self._both_since = self._missing_since = self._slip_since = None
        self._slip_exposure = 0.0
        self._last_slip_evidence = None
        self._previous_slip = False
        self._candidate = self._candidate_since = None
        self._loads.clear()

    def update(self, measurement, operator_jaw=None, operator_roll=None):
        t = measurement.solution_time_s
        if not math.isfinite(t) or (self._clock is not None and t <= self._clock):
            self._clear_timers()
            return self._invalid('Invalid/non-increasing measurement time')
        dt = t-self._clock if self._clock is not None else 0
        self._clock = t
        if dt > self.settings.max_gap_s:
            self._clear_timers()
            self._previous_roll = None
            return self._invalid('Measurement gap: fresh persistence required')
        s = self.settings
        try:
            e = evidence(measurement, s.point_min_N)
        except ValueError as error:
            self._clear_timers()
            return self._invalid(str(error))
        if any(not math.isfinite(n) or n < 0 for n in e['normals']) or any(
                v is not None and not math.isfinite(v) for v in (e['speed'], e['usage'], e['reserve_N'])):
            self._clear_timers()
            return self._invalid('Nonfinite grasp evidence')
        for i, normal in enumerate(e['normals']):
            self._contacts[i] = normal >= (s.contact_off_N if self._contacts[i] else s.contact_on_N)
        both, any_contact = all(self._contacts), any(self._contacts)
        if both:
            self._both_since = t if self._both_since is None else self._both_since
            self._missing_since = None
            if t-self._both_since >= s.acquire_s:
                self._expect_grasp = True
        else:
            self._both_since = None
            self._missing_since = t if self._missing_since is None else self._missing_since
        # Only a valid current operator command is passed by the integration.
        if operator_jaw is not None and math.isfinite(operator_jaw):
            if operator_jaw > s.release_jaw_m:
                self._open_requested = False
            elif (0 <= operator_jaw and self._previous_jaw is not None
                  and self._previous_jaw > s.release_jaw_m and self._expect_grasp):
                self._open_requested = True
            if self._open_requested and self._expect_grasp and 0 <= operator_jaw <= s.release_jaw_m:
                self._release_until = t+s.release_memory_s
            self._previous_jaw = operator_jaw
        release = t <= self._release_until
        if operator_roll is not None and math.isfinite(operator_roll):
            if self._previous_roll is not None and dt > 0 and abs(operator_roll-self._previous_roll)/dt >= s.rotation_rate_rad_s:
                self._rotation_until = t+s.rotation_memory_s
            self._previous_roll = operator_roll
        else:
            self._previous_roll = None
        load = sum(e['normals'])
        self._loads.append((t, load))
        while self._loads and t-self._loads[0][0] > s.history_s:
            self._loads.popleft()
        peak = max(v for _, v in self._loads)
        drop = 1-load/peak if peak > s.contact_on_N else 0.0
        weak = min(e['normals']) < s.weak_on_N
        if (weak or e['usage'] is None or e['reserve_N'] is None or e['reserve_N'] <= 0
                or e['usage'] >= s.usage_on):
            self._risk = True
        elif min(e['normals']) >= s.stable_on_N and e['usage'] is not None and e['usage'] <= s.usage_off:
            self._risk = False
        if e['speed'] is not None:
            if e['speed'] >= s.slip_speed_on_m_s:
                self._moving = True
            elif e['speed'] <= s.slip_speed_off_m_s:
                self._moving = False
        else:
            self._moving = False
        compound_slip = (self._expect_grasp and both and self._moving and not release
                         and (self._risk or drop >= s.load_drop_fraction))
        # Accumulate only adjacent corroborated sample intervals. Brief contact
        # dropouts bridge an episode but contribute NO persistence time.
        if compound_slip:
            if self._last_slip_evidence is None or t-self._last_slip_evidence > s.slip_evidence_gap_s+1e-10:
                self._slip_since, self._slip_exposure = t, 0.0
            elif self._previous_slip:
                self._slip_exposure += dt
            self._last_slip_evidence = t
        elif self._last_slip_evidence is not None and t-self._last_slip_evidence > s.slip_evidence_gap_s+1e-10:
            self._slip_since, self._slip_exposure = None, 0.0
            self._last_slip_evidence = None
        self._previous_slip = compound_slip
        missing_long = self._missing_since is not None and t-self._missing_since >= s.loss_persist_s
        intentional_loss = self._expect_grasp and missing_long and release
        if intentional_loss:
            self._expect_grasp = False
            self._open_requested = False
        if self.state == 'LOST' and release:
            self._expect_grasp = False  # Acknowledge, without relabelling the earlier loss.
        if ((self._expect_grasp and missing_long and not release)
                or (self.state == 'LOST' and not both and not release)):
            desired, reason = 'LOST', 'Established bilateral grasp lost without open-command evidence'
        elif both:
            if compound_slip and (self.state == 'SUSPECTED_SLIP' or self._slip_exposure >= s.slip_persist_s-1e-10):
                desired, reason = 'SUSPECTED_SLIP', 'Persistent tangential motion plus friction/load risk'
            elif self.state in ('FREE', 'UNILATERAL', 'LOST'):
                desired, reason = 'BILATERAL', 'Bilateral acquisition'
            elif release:
                desired, reason = 'BILATERAL', 'Opening command: release-related motion is not a slip alarm'
            elif self._risk:
                desired, reason = 'MARGINAL', 'Low normal loading or low per-point friction reserve'
            elif self._moving:
                desired, reason = 'BILATERAL', 'Relative motion without corroborating friction/load risk'
            elif e['speed'] is not None and (e['speed'] <= s.slip_speed_off_m_s or self.state == 'STABLE'):
                desired, reason = 'STABLE', 'Persistent loaded bilateral contact, reserve and low relative motion'
            else:
                desired, reason = 'BILATERAL', 'Waiting for quiet contact evidence'
        elif self.state == 'SUSPECTED_SLIP' and self._expect_grasp and not release:
            desired, reason = 'SUSPECTED_SLIP', 'Slip history; waiting for contact-loss persistence'
        elif self._expect_grasp and not release:
            desired, reason = ('UNILATERAL' if any_contact else 'MARGINAL'), 'Contact interruption; confirming grasp loss'
        else:
            desired = 'UNILATERAL' if any_contact else 'FREE'
            reason = 'Command-consistent release' if intentional_loss else 'One-sided contact' if any_contact else 'No persistent pad loading'
        duration = (s.stable_persist_s if desired == 'STABLE' else s.marginal_persist_s if desired == 'MARGINAL'
                    else 0.0 if desired in ('LOST', 'SUSPECTED_SLIP') else s.contact_persist_s)
        if self.state == 'SUSPECTED_SLIP' and desired not in ('SUSPECTED_SLIP', 'LOST'):
            duration = max(duration, s.recover_s)
        if desired == self.state:
            self._candidate = self._candidate_since = None
        else:
            if desired != self._candidate:
                self._candidate, self._candidate_since = desired, t
            if t-self._candidate_since >= duration-1e-10:
                previous = self.state
                self.state, self.state_since = desired, t
                self.event_id += 1
                kind = ('unexpected_loss' if desired == 'LOST' else 'slip_warning' if desired == 'SUSPECTED_SLIP'
                        else 'intentional_release' if release and previous != 'LOST' and not both else 'transition')
                self.last_event = dict(id=self.event_id, time_s=t, previous=previous, state=desired, kind=kind, reason=reason)
                self.events.append(self.last_event)
                self._candidate = self._candidate_since = None
        return dict(valid=True, state=self.state, state_since_s=self.state_since, reason=reason,
            reserve_fraction=e['reserve_fraction'], reserve_N=e['reserve_N'], max_utilization=e['usage'],
            tangent_speed_m_s=e['speed'], normal_min_N=min(e['normals']), normal_drop_fraction=drop,
            release_intent=release, rotation_command_active=t <= self._rotation_until,
            slip_warning=self.state in ('SUSPECTED_SLIP', 'LOST'), event_id=self.event_id, last_event=self.last_event)

    def _invalid(self, reason):
        return dict(valid=False, state=self.state, state_since_s=self.state_since, reason=reason,
            reserve_fraction=None, reserve_N=None, max_utilization=None, tangent_speed_m_s=None,
            normal_min_N=None, normal_drop_fraction=None, release_intent=False, rotation_command_active=False,
            slip_warning=self.state in ('SUSPECTED_SLIP', 'LOST'), event_id=self.event_id, last_event=self.last_event)


def estimate_csv(estimate, events=()):
    keys = ('valid', 'state', 'state_since_s', 'reason', 'reserve_fraction', 'reserve_N', 'max_utilization',
            'tangent_speed_m_s', 'normal_min_N', 'normal_drop_fraction', 'release_intent',
            'rotation_command_active', 'slip_warning', 'event_id')
    row = {'estimate_'+k: estimate[k] if estimate else None for k in keys}
    event = estimate['last_event'] if estimate else None
    for key in ('time_s', 'previous', 'state', 'kind'):
        row['estimate_event_'+key] = event[key] if event else None
    row['estimate_recent_events_json'] = json.dumps(list(events), separators=(',', ':'))
    return row


def draw_estimate(cv2, canvas, estimate):
    cv2.rectangle(canvas, (4, 190), (420, 265), (12, 12, 12), -1)
    if not estimate:
        lines = ['H5.2: waiting for measurements']
    else:
        reserve = estimate['reserve_fraction']
        lines = [f"H5.2 {estimate['state']} | {'VALID' if estimate['valid'] else 'STALE'}",
                 f"Worst-point reserve: {'--' if reserve is None else f'{100*reserve:.1f}%'} | release: {estimate['release_intent']}",
                 (f"E{estimate['event_id']} {estimate['last_event']['previous']}>{estimate['last_event']['state']} @{estimate['last_event']['time_s']:.2f}s"
                  if estimate['last_event'] else 'No transition event')]
    for i, line in enumerate(lines):
        color = (0, 100, 255) if estimate and estimate['slip_warning'] else (0, 230, 180)
        cv2.putText(canvas, line, (9, 209+23*i), cv2.FONT_HERSHEY_SIMPLEX, .43, color, 1)
