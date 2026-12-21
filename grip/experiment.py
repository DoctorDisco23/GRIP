import argparse
import csv
import json
from pathlib import Path
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HEADER = 'time_s,closure_cmd_m,lift_cmd_m,left_q_m,right_q_m,lift_m,object_z_m,left_effort_N,right_effort_N,lift_effort_N,left_normal_N,right_normal_N,left_tangent_N,right_tangent_N,relative_z_m'


def evaluate(a):
    t=a[:,0]; hold=(t>=2.6)&(t<=3.4); lift=(t>=1.5)&(t<=3.5)
    normal=np.max(a[:,10:12],axis=1)
    rel=a[:,14]; initial=rel[np.searchsorted(t,1.5)]
    supported=a[:,6] > .075
    drops=int(np.sum(supported[:-1]&~supported[1:]&(t[1:]<3.5)))
    return dict(success=bool(np.min(a[hold,6])>=.125),
        min_hold_height_m=float(np.min(a[hold,6])),
        slip_proxy_m=float(np.max(np.abs(rel[lift]-initial))), dropped_events=drops,
        peak_normal_N=float(np.max(normal)), excessive_exposure_Ns=float(np.trapezoid(np.maximum(normal-10,0),t)),
        closure_rmse_m=float(np.sqrt(np.mean((a[:,3:5]-a[:,1,None])**2))),
        lift_rmse_m=float(np.sqrt(np.mean((a[:,5]-a[:,2])**2))),
        released=bool(a[-1,6]<.03 and normal[-1]<.1))


def main():
    p=argparse.ArgumentParser(); p.add_argument('--engine',choices=['mujoco','reduced'],default='mujoco'); p.add_argument('--scenario'); p.add_argument('--view',action='store_true'); args=p.parse_args()
    if args.engine=='mujoco':
        from .mjplant import run
    else:
        if args.view: p.error('--view requires MuJoCo')
        from .reduced import run
    scenarios=json.loads((ROOT/'experiments.json').read_text())
    if args.scenario:
        scenarios=[s for s in scenarios if s['name']==args.scenario]
        if not scenarios: p.error('unknown scenario')
    out=ROOT/'results'/args.engine; out.mkdir(parents=True,exist_ok=True)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(3,1,figsize=(10,10),sharex=True,layout='constrained')
    summary=[]
    for s in scenarios:
        start=time.perf_counter(); a=run(s,view=args.view) if args.engine=='mujoco' else run(s); elapsed=time.perf_counter()-start
        if not np.isfinite(a).all(): raise RuntimeError('non-finite result')
        np.savetxt(out/(s['name']+'.csv'),a,delimiter=',',header=HEADER,comments='',fmt='%.9g')
        m={'scenario':s['name'],**evaluate(a),'runtime_s':elapsed}; summary.append(m); print(m)
        axs[0].plot(a[:,0],1000*a[:,6],label=s['name']); axs[1].plot(a[:,0],np.max(a[:,10:12],axis=1)); axs[2].plot(a[:,0],1000*a[:,14])
    axs[0].axhline(125,ls='--',color='gray',label='hold criterion'); axs[0].legend(ncol=2)
    axs[1].axhline(10,ls='--',color='gray'); axs[0].set_ylabel('Object height (mm)'); axs[1].set_ylabel('Max jaw normal (N)'); axs[2].set_ylabel('Object relative to jaws (mm)'); axs[2].set_xlabel('Time (s)')
    for ax in axs: ax.axvspan(2.8,3.1,color='gray',alpha=.12); ax.grid(alpha=.2)
    fig.suptitle(f'GRIP B0 — {args.engine.upper()} | scripted development cases')
    fig.savefig(out/'comparison.png',dpi=150); plt.close(fig)
    with (out/'summary.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)


if __name__=='__main__': main()
