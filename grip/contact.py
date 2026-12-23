"""H5.1 native rigid-contact measurements. Read-only; forces act on the object.

Read immediately after mj_step, before any other forward/sync call. For the
existing implicitfast integrator the solved caches describe the step's START,
not the newly integrated qpos/qvel. Pass that solve time explicitly.
"""
from dataclasses import asdict, dataclass
import math

import mujoco as mj
import numpy as np

NORMAL_EPS = 1e-9  # N: division/centroid guard, not a tactile resolution claim.
CONTACT_THRESHOLD = 1e-6  # N: force-bearing state threshold.


def friction_usage(normal, tangents, friction):
    """Elliptic sliding-cone usage; None when its normalization is undefined."""
    if normal <= NORMAL_EPS:
        return None
    terms = []
    for force, mu in zip(tangents, friction):
        if mu <= 0:
            if abs(force) > NORMAL_EPS:
                return None
            terms.append(0.0)
        else:
            terms.append(float(force)/(float(mu)*normal))
    return math.hypot(*terms)


@dataclass(frozen=True)
class ContactPoint:
    index: int
    geom1: int
    geom2: int
    normal_N: float
    tangent_N: float
    wrench_contact: tuple
    force_world_N: tuple
    normal_on_object_world: tuple
    position_world_m: tuple
    friction: tuple
    utilization: float | None
    relative_tangent_world_m_s: tuple
    tangent_speed_m_s: float


def decode_contact(index, contact, wrench, object_geom, relative_velocity):
    """Contact frame axes are ROWS; +force acts on geom2, -force on geom1."""
    frame = np.asarray(contact.frame).reshape(3, 3)
    sign = 1 if int(contact.geom2) == object_geom else -1
    normal = max(0.0, float(wrench[0]))
    relative_velocity = np.asarray(relative_velocity)
    tangent_velocity = relative_velocity-frame[0]*np.dot(frame[0], relative_velocity)
    return ContactPoint(int(index), int(contact.geom1), int(contact.geom2), normal,
        float(np.linalg.norm(wrench[1:3])), tuple(float(x) for x in wrench),
        tuple(sign*(frame.T @ wrench[:3])), tuple(sign*frame[0]), tuple(contact.pos),
        tuple(float(x) for x in contact.friction[:2]),
        friction_usage(normal, wrench[1:3], contact.friction[:2]) if contact.dim >= 3 else None,
        tuple(tangent_velocity), float(np.linalg.norm(tangent_velocity)))


def summarize(points, detected_count=0):
    normal = sum(p.normal_N for p in points)
    force = np.sum([p.force_world_N for p in points], axis=0) if points else np.zeros(3)
    centroid = (np.sum([np.asarray(p.position_world_m)*p.normal_N for p in points], axis=0)/normal
                if normal > NORMAL_EPS else None)
    utilization = [p.utilization for p in points if p.utilization is not None]
    return dict(contact=normal > CONTACT_THRESHOLD, count=len(points), detected_count=detected_count,
        loaded_count=sum(p.normal_N > CONTACT_THRESHOLD for p in points), normal_N=float(normal),
        tangent_N=float(sum(p.tangent_N for p in points)), force_world_N=force.tolist(),
        resultant_N=float(np.linalg.norm(force)), position_world_m=centroid.tolist() if centroid is not None else None,
        friction_min=[min(p.friction[k] for p in points) for k in (0, 1)] if points else None,
        friction_max=[max(p.friction[k] for p in points) for k in (0, 1)] if points else None,
        utilization_max=max(utilization) if utilization else None,
        tangent_speed_max_m_s=max((p.tangent_speed_m_s for p in points), default=None))


@dataclass(frozen=True)
class GraspMeasurement:
    solution_time_s: float
    left_points: tuple
    right_points: tuple
    left_detected: int
    right_detected: int

    def summary(self):
        left = summarize(self.left_points, self.left_detected)
        right = summarize(self.right_points, self.right_detected)
        total = left['normal_N']+right['normal_N']
        imbalance = left['normal_N']-right['normal_N']
        return dict(solution_time_s=self.solution_time_s, left=left, right=right,
            bilateral=left['contact'] and right['contact'], total_normal_N=total,
            imbalance_N=imbalance, imbalance_fraction=imbalance/total if total > NORMAL_EPS else None,
            force_world_N=(np.array(left['force_world_N'])+right['force_world_N']).tolist())

    def per_contact(self):
        return dict(left=[asdict(p) for p in self.left_points], right=[asdict(p) for p in self.right_points])


def point_velocity(model, data, geom, position, velocity=None):
    """World velocity at a point, using cached geom-centred rot:lin velocity."""
    if velocity is None:
        velocity = np.zeros(6)
        mj.mj_objectVelocity(model, data, mj.mjtObj.mjOBJ_GEOM, geom, velocity, 0)
    return velocity[3:]+np.cross(velocity[:3], np.asarray(position)-data.geom_xpos[geom])


class GraspSensor:
    def __init__(self, model):
        self.model = model
        if model.opt.cone != mj.mjtCone.mjCONE_ELLIPTIC:
            raise ValueError('H5.1 utilization currently requires the existing elliptic friction cone')
        self.object_geom = model.geom('object_geom').id
        self.pads = {model.geom('left_pad').id: 'left', model.geom('right_pad').id: 'right'}
        for geom, body in [(self.object_geom, 'object'), *[(p, side) for p, side in self.pads.items()]]:
            if model.geom_bodyid[geom] != model.body(body).id:
                raise ValueError(f'Unexpected owner body for grasp geom {geom}')

    def classify(self, geom1, geom2):
        if geom1 == self.object_geom:
            return self.pads.get(geom2)
        if geom2 == self.object_geom:
            return self.pads.get(geom1)
        return None

    def read(self, data, solution_time_s):
        points = dict(left=[], right=[])
        detected = dict(left=0, right=0)
        velocities = {}
        for index in range(data.ncon):
            c = data.contact[index]
            side = self.classify(int(c.geom1), int(c.geom2))
            if side is None:
                continue
            detected[side] += 1
            if c.efc_address < 0:
                continue  # Geometric candidate without an active force constraint.
            if c.dim not in (1, 3):
                raise ValueError('H5.1 measures sliding friction only; torsional/rolling contacts need a full wrench cone')
            for geom in (int(c.geom1), int(c.geom2)):
                if geom not in velocities:
                    velocity = np.zeros(6)
                    mj.mj_objectVelocity(self.model, data, mj.mjtObj.mjOBJ_GEOM, geom, velocity, 0)
                    velocities[geom] = velocity
            pad = int(c.geom1) if c.geom2 == self.object_geom else int(c.geom2)
            relative = (point_velocity(self.model, data, self.object_geom, c.pos, velocities[self.object_geom])
                        -point_velocity(self.model, data, pad, c.pos, velocities[pad]))
            wrench = np.zeros(6)
            mj.mj_contactForce(self.model, data, index, wrench)
            points[side].append(decode_contact(index, c, wrench, self.object_geom, relative))
        return GraspMeasurement(float(solution_time_s), tuple(points['left']), tuple(points['right']),
                                detected['left'], detected['right'])


def grasp_csv(summary):
    """Fixed columns even before the first solve; None becomes an empty CSV cell."""
    row = {}
    for field in ('solution_time_s', 'bilateral', 'total_normal_N', 'imbalance_N', 'imbalance_fraction'):
        row['grasp_'+field] = summary[field] if summary else None
    for side in ('left', 'right'):
        pad = summary[side] if summary else None
        for field in ('contact', 'count', 'detected_count', 'normal_N', 'tangent_N', 'resultant_N',
                      'utilization_max', 'tangent_speed_max_m_s'):
            row[f'grasp_{side}_{field}'] = pad[field] if pad else None
        for field in ('force_world_N', 'position_world_m'):
            vector = pad[field] if pad else None
            for axis, value in zip('xyz', vector if vector is not None else (None, None, None)):
                row[f'grasp_{side}_{field}_{axis}'] = value
        for field in ('friction_min', 'friction_max'):
            vector = pad[field] if pad else None
            for axis, value in zip(('t1', 't2'), vector if vector is not None else (None, None)):
                row[f'grasp_{side}_{field}_{axis}'] = value
    return row


def draw_grasp(cv2, canvas, summary, history, camera_width):
    """Small read-only overlay; history contains 20 Hz normal-load samples."""
    right = min(camera_width-8, 650)
    cv2.rectangle(canvas, (4, 78), (right, 187), (12, 12, 12), -1)
    if summary is None:
        lines = ['H5.1: waiting for a solved contact sample']
    else:
        def value(v, scale=1):
            return '--' if v is None else f'{v*scale:.2f}'
        lines = []
        for side in ('left', 'right'):
            pad = summary[side]
            lines.append(f"{side[0].upper()} {'ON' if pad['contact'] else 'OFF'} {pad['count']}pt | N {pad['normal_N']:.2f} T {pad['tangent_N']:.2f} N | Umax {value(pad['utilization_max'])}")
        lines.append(f"Bilateral {summary['bilateral']} | sum N {summary['total_normal_N']:.2f} | dN {summary['imbalance_N']:+.2f} N")
        lines.append('vt max L/R '+value(summary['left']['tangent_speed_max_m_s'], 1000)+' / '
                     +value(summary['right']['tangent_speed_max_m_s'], 1000)+' mm/s (evidence)')
    for i, line in enumerate(lines):
        cv2.putText(canvas, line, (9, 99+24*i), cv2.FONT_HERSHEY_SIMPLEX, .43, (240, 240, 240), 1)
    if history and camera_width >= 610:
        x0, x1, y0, y1 = camera_width-201, camera_width-10, 200, 270
        scale = max(5.0, max(max(item[1:]) for item in history)*1.1)
        end = history[-1][0]
        cv2.rectangle(canvas, (x0, y0-17), (x1, y1+1), (12, 12, 12), -1)
        cv2.putText(canvas, f'L/R normal 0..{scale:.1f} N', (x0, y0-4), cv2.FONT_HERSHEY_SIMPLEX, .35, (240, 240, 240), 1)
        for column, color in ((1, (255, 220, 0)), (2, (255, 100, 255))):
            previous = None
            for item in history:
                point = (int(x0+(x1-x0)*max(0, (item[0]-end+5)/5)), int(y1-(y1-y0)*item[column]/scale))
                if previous is not None:
                    cv2.line(canvas, previous, point, color, 1)
                previous = point
