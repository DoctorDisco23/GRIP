import math
import numpy as np

MAX_CLOSURE = 0.034


def scripted(t, closure):
    """Operator input only. No object properties or plant feedback."""
    q = np.interp(t, [0, .5, 1.2, 4.7, 5.2, 5.5], [0, 0, closure, closure, 0, 0])
    h = np.interp(t, [0, 1.5, 2.5, 3.5, 4.5, 5.5], [0, 0, .13, .13, 0, 0])
    return float(np.clip(q, 0, MAX_CLOSURE)), float(h)


def pinch_ratio(points, width=1, height=1):
    """Image-plane thumb/index distance divided by wrist/middle MCP distance."""
    p = np.asarray(points, dtype=float)[:, :2] * [width, height]
    scale = np.linalg.norm(p[0] - p[9])
    if scale < 1e-6 or not np.isfinite(p).all():
        return None
    return float(np.linalg.norm(p[4] - p[8]) / scale)


class Gesture:
    def __init__(self, closed, opened, tau=.12, timeout=.5):
        if not all(math.isfinite(x) for x in (closed, opened, tau, timeout)) or not (0 <= closed < opened and tau > 0 and timeout > 0):
            raise ValueError('invalid calibration/filter')
        self.closed, self.opened, self.tau, self.timeout = closed, opened, tau, timeout
        self.q = 0.
        self.last_seen = None

    def update(self, ratio, t, dt):
        if dt < 0:
            raise ValueError('negative timestep')
        if ratio is None or not math.isfinite(ratio):
            # Brief occlusion holds; persistent loss releases in simulation only.
            if self.last_seen is None or t - self.last_seen >= self.timeout:
                self.q = 0.
            return self.q
        self.last_seen = t
        target = MAX_CLOSURE * np.clip((self.opened-ratio)/(self.opened-self.closed), 0, 1)
        self.q += -math.expm1(-dt/self.tau) * (target-self.q)
        return float(self.q)
