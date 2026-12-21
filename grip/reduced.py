"""Diagnostic reduced-order plant, NOT a MuJoCo replacement or hardware validation.

Symmetric jaws; fixed horizontal object alignment, no rotational DOFs.
Regularized kinetic friction; no exact static friction or contact moments.
"""
import numpy as np
from scipy.integrate import solve_ivp
from .commands import scripted

DT = .005
G = 9.81


def run(s, max_step=.002):
    mass, mu, k = s['mass'], s['mu'], s['stiffness']
    def signals(t, y):
        q, dq, h, dh, z, dz = y
        qc, hc = scripted(t, s['closure'])
        effort = np.clip(1000*(qc-q)-12*dq, -30, 30)
        lift_effort = np.clip(1500*(hc-h)-60*dh, -100, 100)
        overlap = abs(z-(.035+h)) < .053
        normal = max(0., k*(q-.020)+25*dq) if q > .020 and overlap else 0.
        friction = mu*normal*np.tanh((dh-dz)/.002)
        ground = max(0., 20000*(.025-z)-50*dz) if z < .025 else 0.
        disturbance = -s['disturbance'] if 2.8 <= t < 3.1 else 0.
        jaw_stop = -30000*max(q-.034,0)+30000*max(-q,0)
        lift_stop = -30000*max(h-.16,0)+30000*max(-h,0)
        return qc,hc,effort,lift_effort,normal,friction,ground,disturbance,jaw_stop,lift_stop
    def rhs(t,y):
        q,dq,h,dh,z,dz = y
        _,_,f,l,n,ft,ground,d,js,ls = signals(t,y)
        return [dq,(f-n-2*dq+js)/.042,dh,(l-.68*G-2*ft-5*dh+ls)/.68,dz,(2*ft+ground-mass*G+d)/mass]
    times = np.linspace(0,5.5,1101)
    sol = solve_ivp(rhs,(0,5.5),[0,0,0,0,.025,0],t_eval=times,method='LSODA',rtol=2e-6,atol=1e-8,max_step=max_step)
    if not sol.success or not np.isfinite(sol.y).all():
        raise RuntimeError(sol.message)
    rows=[]
    for t,y in zip(sol.t,sol.y.T):
        q,dq,h,dh,z,dz=y
        qc,hc,f,l,n,ft,*_=signals(t,y)
        rows.append([t,qc,hc,q,q,h,z,f,f,l,n,n,ft,ft,z-(.035+h)])
    return np.array(rows)
