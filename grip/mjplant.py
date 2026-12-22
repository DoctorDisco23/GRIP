"""Full contact engine adapter; requires MuJoCo. Log signals are evaluator-only."""
from pathlib import Path
import numpy as np
from .commands import scripted

ASSET = Path(__file__).resolve().parents[1] / 'assets' / 'gripper.xml'


def build(s):
    import mujoco as mj
    import xml.etree.ElementTree as ET
    root = ET.parse(ASSET).getroot()
    obj = root.find('.//geom[@name="object_geom"]')
    obj.set('mass', str(s['mass']))
    obj.set('friction', f"{s['mu']} 0.005 0.0001")
    # Positive solref uses time constant/damping ratio; not Young's modulus.
    # M1 uses fixed solver compliance; reduced-model stiffness is not equivalent.
    return mj.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))


def run(s, view=False, roll=0.0):
    """Run the original cycle; optional fixed wrist command is in radians."""
    import mujoco as mj
    import contextlib
    model = build(s)
    data = mj.MjData(model)
    oid = model.body('object').id
    og = model.geom('object_geom').id
    pads = [model.geom(n).id for n in ('left_pad','right_pad')]
    joints = [model.joint(n).qposadr[0] for n in ('left_slide','right_slide','lift')]
    actuators = [model.actuator(n).id for n in ('left_cmd','right_cmd','lift_cmd')]
    data.ctrl[model.actuator('roll_cmd').id] = roll
    rows=[]
    if view:
        import mujoco.viewer
        context = mujoco.viewer.launch_passive(model,data)
    else:
        context = contextlib.nullcontext(None)
    with context as viewer:
        import time
        start=time.perf_counter()
        for i in range(2751):
            t = i*model.opt.timestep
            q,h = scripted(t,s['closure'])
            data.ctrl[actuators] = (q,q,h)
            data.xfrc_applied[oid,2] = -s['disturbance'] if 2.8 <= t < 3.1 else 0.
            mj.mj_forward(model,data)
            normals=np.zeros(2); tangential=np.zeros(2)
            for j in range(data.ncon):
                c=data.contact[j]
                for k,pad in enumerate(pads):
                    if {int(c.geom1),int(c.geom2)} == {og,pad}:
                        f=np.zeros(6); mj.mj_contactForce(model,data,j,f)
                        normals[k]+=f[0]
                        tangential[k]+=np.linalg.norm(f[1:3])
            a,b,l=data.qpos[joints]
            z=data.xpos[oid,2]
            rows.append([t,q,h,a,b,l,z,*data.actuator_force[actuators],*normals,*tangential,z-(.035+l)])
            if viewer is not None:
                if not viewer.is_running():
                    raise RuntimeError('viewer closed before experiment completed')
                if i%10==0:
                    viewer.sync(); time.sleep(max(0,start+t-time.perf_counter()))
            mj.mj_step(model,data)
    return np.asarray(rows)
