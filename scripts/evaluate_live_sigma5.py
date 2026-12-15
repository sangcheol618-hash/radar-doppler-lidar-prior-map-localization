#!/usr/bin/env python3
"""Fixed-frame ATE and 1/5-second SE(3) relative error; no trajectory alignment."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation, Slerp


def statistics(x):
    return dict(samples=len(x),rmse=float(np.sqrt(np.mean(x*x))),median=float(np.median(x)),
                p95=float(np.percentile(x,95)),max=float(np.max(x))) if len(x) else None


def errors(poses,ref,origin):
    lo=max(poses[0,0],ref[0,0]);hi=min(poses[-1,0],ref[-1,0])
    t=np.arange(lo,hi,.1)
    if len(t)<20:raise ValueError('Insufficient overlapping trajectory')
    def interpolate(rows):
        return (np.column_stack([np.interp(t,rows[:,0],rows[:,j]) for j in (1,2,3)]),
                Slerp(rows[:,0],Rotation.from_quat(rows[:,4:8]))(t))
    p,q=interpolate(poses);r,qr=interpolate(ref)
    # Do not interpolate across long trajectory holes.
    index=np.clip(np.searchsorted(poses[:,0],t,side='right'),1,len(poses)-1)
    valid=(poses[index,0]-poses[index-1,0])<=.2
    pe=np.linalg.norm(p-r,axis=1);ae=np.degrees((qr.inv()*q).magnitude())
    relative={}
    for seconds in (1,5):
        lag=seconds*10
        if len(t)<=lag:relative[str(seconds)]={'samples':0};continue
        keep=valid[:-lag]&valid[lag:]
        # Reject a pair if ANY intermediate timestamp lacks support.
        bad=np.r_[0,np.cumsum(~valid)]
        keep&=(bad[lag+1:]-bad[:-lag-1])==0
        dp=q[:-lag].inv().apply(p[lag:]-p[:-lag]);dr=qr[:-lag].inv().apply(r[lag:]-r[:-lag])
        dq=q[:-lag].inv()*q[lag:];dqr=qr[:-lag].inv()*qr[lag:]
        relative[str(seconds)]=dict(translation_m=statistics(np.linalg.norm(dp-dr,axis=1)[keep]),
            rotation_deg=statistics(np.degrees((dqr.inv()*dq).magnitude())[keep]))
    table=np.column_stack([t-origin,pe,ae,p-r,valid])
    return table,dict(ate_position_m=statistics(pe[valid]),ate_orientation_deg=statistics(ae[valid]),
        rpe_seconds=relative,compared_interval_s=[lo-origin,hi-origin],
        excluded_interpolated_samples=int((~valid).sum()),endpoint_error_m=float(pe[-1]))


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('run',type=Path)
    ap.add_argument('--test-only',action='store_true');args=ap.parse_args()
    if args.test_only:
        t=np.arange(0,10,.05);p=np.column_stack([t,t,np.zeros((len(t),2)),np.zeros((len(t),3)),np.ones(len(t))])
        _,m=errors(p,p,0);assert m['ate_position_m']['max']==0
        shifted=p.copy();shifted[:,1]+=3
        _,m=errors(shifted,p,0);assert np.isclose(m['ate_position_m']['rmse'],3)
        assert m['rpe_seconds']['1']['translation_m']['max']<1e-12
        print('PASS: identical trajectories; fixed-frame offset affects ATE, not relative error');return
    settings=json.loads((args.run/'settings.json').read_text());runtime=json.loads((args.run/'runtime.json').read_text())
    poses=np.atleast_2d(np.loadtxt(args.run/'poses.csv',delimiter=',',skiprows=1))
    ref=np.loadtxt(settings['reference'],delimiter=',',skiprows=1)
    if len(poses)<2 or np.any(np.diff(poses[:,0])<0):raise ValueError('Insufficient/non-monotonic trajectory')
    # Coincident IMU/Radar events may have the same timestamp; keep the final posterior.
    poses=poses[np.r_[np.diff(poses[:,0])>0,True]]
    table,metrics=errors(poses,ref,settings['reference_origin_s'])
    np.savetxt(args.run/'trajectory_errors.csv',table,delimiter=',',
        header='relative_s,position_error_m,orientation_error_deg,dx,dy,dz,valid',comments='')
    item=json.loads(Path(settings['plan']).read_text())['sequences'][settings['sequence']]
    labelpath=Path(item.get('reference_labels',str(Path(settings['reference']).parent/'reference_labels.csv')))
    phases=[]
    if labelpath.exists():
        labels=np.loadtxt(labelpath,delimiter=',',skiprows=1)
        bounds=np.r_[0,np.flatnonzero(np.diff(labels[:,1])!=0)+1,len(labels)]
        for a,b in zip(bounds[:-1],bounds[1:]):
            lo=labels[a,0]-settings['reference_origin_s'];hi=(labels[b,0] if b<len(labels) else labels[-1,0]+.1)-settings['reference_origin_s']
            mask=(table[:,0]>=lo)&(table[:,0]<hi)&(table[:,6]>0)
            if not mask.any():continue
            matches=json.loads((args.run/'matches.json').read_text())
            selected=[r for r in matches if lo<=r['relative_s']<hi]
            phases.append(dict(start_s=float(lo),end_s=float(hi),released_smoke_state=int(labels[a,1]),
                position_m=statistics(table[mask,1]),orientation_deg=statistics(table[mask,2]),
                endpoint_error_m=float(table[mask,1][-1]),icp_accepted=sum(r['accepted'] for r in selected),icp_attempts=len(selected)))
    audit=np.atleast_2d(np.genfromtxt(args.run/'event_audit.csv',delimiter=',',names=True,dtype=None,encoding=None))
    lag=np.array([row['clock_lag_s'] for row in audit.ravel()])
    runtime['clock_lag_p50_p95_max_s']=np.percentile(lag,[50,95,100]).tolist() if len(lag) else None
    expected=json.loads((args.run/'input_manifest.json').read_text()).get('expected_topic_counts',{})
    topicmap={'imu':'/imu/data','lidar':'/livox/lidar','radar':'/ti_mmwave/radar_scan_pcl_0'}
    runtime['expected_messages']=expected
    runtime['missing_from_bag_counts']={k:expected.get(topicmap[k],0)-v for k,v in runtime['received_messages'].items()}
    report=dict(online_bag_replay=True,posthoc_alignment=False,independent_gt=False,
        reference_kind='FAST-LIO2 mapping trajectory in the fixed map frame' if item.get('reference_kind')=='mapping' else 'Public method-generated reference, pre-aligned to fixed map',
        metrics=metrics,phases=phases,runtime=runtime,
        validity_notes=['No post-hoc SE3 alignment or scale fitting.',
            'Reference used once for initial p/q/v, then only offline evaluation.',
            'ATE is fixed-frame error; RPE is SE3 relative error at 1s and 5s, sampled at 10Hz.',
            'Nonzero missing/late counts, excessive latency or incomplete duration invalidate a real-time performance claim.',
            'Released normal/smoke labels are evaluation categories, not switching inputs.'])
    (args.run/'evaluation.json').write_text(json.dumps(report,indent=2))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(3,1,figsize=(12,9),sharex=True)
    axes[0].plot(table[:,0],table[:,1]);axes[0].set_ylabel('Position error [m]')
    axes[1].plot(table[:,0],table[:,2]);axes[1].set_ylabel('Orientation error [deg]')
    for i,label in enumerate(('X','Y','Z')):axes[2].plot(table[:,0],table[:,3+i],label=label)
    axes[2].legend();axes[2].set_ylabel('Map-frame axis error [m]');axes[2].set_xlabel('Reference relative time [s]')
    for phase in phases:
        if phase['released_smoke_state']==1:
            for ax in axes:ax.axvspan(phase['start_s'],phase['end_s'],color='gray',alpha=.15)
    for ax in axes:ax.grid()
    fig.tight_layout();fig.savefig(args.run/'trajectory_errors.png',dpi=140);plt.close(fig)
    print(json.dumps(metrics,indent=2));print('Evaluation:',args.run/'evaluation.json')


if __name__=='__main__':main()
