#!/usr/bin/env python3
"""Evidence tables/plots for a completed frozen paper batch."""
import argparse,json
from pathlib import Path
from collections import Counter
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def stats(values):
    return dict(samples=len(values),rmse=float(np.sqrt(np.mean(values**2))),
                median=float(np.median(values)),p95=float(np.percentile(values,95)),max=float(np.max(values))) if len(values) else None


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('batch',type=Path)
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    results=json.loads((args.batch/'results.json').read_text());summary=json.loads((args.batch/'summary.json').read_text())
    details=[]
    for item in results:
        run=Path(item['run']);table=np.loadtxt(run/'trajectory_errors.csv',delimiter=',',skiprows=1)
        settings=json.loads((run/'settings.json').read_text());config=json.loads((run/'cpp_config.json').read_text())
        matches=json.loads((run/'matches.json').read_text());phases=[]
        accepted=[r for r in matches if r['accepted']]
        for i,phase in enumerate(item['phases']):
            selected=[r for r in matches if phase['start_s']<=r['relative_s']<phase['end_s']]
            phases.append(dict(**phase,quality_pass=sum(r.get('icp_quality_accepted',False) for r in selected),
                rejection_reasons=dict(Counter(str(r['reason']) for r in selected if not r['accepted']))))
        valid=table[:,6]>0
        first_smoke=next((p['start_s'] for p in phases if p['released_smoke_state']==1),None)
        before=valid&(table[:,0]<first_smoke) if first_smoke is not None else valid
        final=phases[-1] if phases else None
        details.append(dict(name=item['name'],variant=item['variant'],run=str(run),metrics=item['metrics'],
            phases=phases,pre_smoke_position=stats(table[before,1]),pre_smoke_orientation=stats(table[before,2]),
            final_normal_position=final['position_m'] if final and final['released_smoke_state']==0 else None,
            last_accepted_lidar_s=accepted[-1]['relative_s'] if accepted else None,
            total_rejection_reasons=dict(Counter(str(r['reason']) for r in matches if not r['accepted'])),
            radar_updates=item['runtime']['radar_updates'],radar_map_attempts=item['runtime']['radar_map_attempts'],
            messages_valid=item['delivery_valid'],
            position_axis_rmse_m=np.sqrt(np.mean(table[valid,3:6]**2,axis=0)).tolist(),
            initial_p=config['p'],initial_v=config['v'],initial_q=config['q'],
            map_sha256=settings['map_sha256'],reference_sha256=settings['reference_sha256'],
            calibration_sha256=settings['calibration_sha256']))
    invariants={}
    for name in ['Clean Data2','Smoke18','Smoke19','Smoke20']:
        on=next(d for d in details if d['name']==name and d['variant']=='doppler_on')
        off=next(d for d in details if d['name']==name and d['variant']=='doppler_off')
        keys=['initial_p','initial_v','initial_q','map_sha256','reference_sha256','calibration_sha256']
        invariants[name]={key:on[key]==off[key] for key in keys}
        fig,axes=plt.subplots(2,1,figsize=(12,7),sharex=True)
        for row in [on,off]:
            table=np.loadtxt(Path(row['run'])/'trajectory_errors.csv',delimiter=',',skiprows=1)
            axes[0].plot(table[:,0],np.maximum(table[:,1],.001),label=row['variant'])
            axes[1].plot(table[:,0],table[:,2],label=row['variant'])
        for phase in on['phases']:
            if phase['released_smoke_state']==1:
                for ax in axes:ax.axvspan(phase['start_s'],phase['end_s'],color='.5',alpha=.15)
        axes[0].set_yscale('log');axes[0].set_ylabel('Position error [m, log scale]')
        axes[1].set_ylabel('Orientation error [deg]');axes[1].set_xlabel('Reference relative time [s]')
        axes[0].set_title(name+' | Radar map OFF; gray: released smoke')
        for ax in axes:ax.legend();ax.grid(alpha=.3)
        fig.tight_layout();fig.savefig(args.output/(name.replace(' ','_')+'_comparison.png'),dpi=150);plt.close(fig)
    report=dict(batch=str(args.batch.resolve()),details=details,paired_input_checks=invariants,
        all_messages_valid=all(d['messages_valid'] for d in details),
        radar_map_disabled_everywhere=all(d['radar_map_attempts']==0 for d in details),
        protocol_summary=summary,limitations=[
            'Internal ablation, not superiority over externally tuned LiDAR-IMU algorithms.',
            'Non-independent reference and supplied initial pose/velocity.',
            'First LiDAR reapproval is not proof of correct stable recovery.',
            'Large OFF errors include loss of map capture and possibly harmful accepted pose updates.',
            'Released smoke/normal category does not separate smoke attenuation from path/viewpoint/IMU motion.'])
    (args.output/'batch_report.json').write_text(json.dumps(report,indent=2)+'\n')
    for d in details:
        print(d['name'],d['variant'],'pre',d['pre_smoke_position']['rmse'],'lastnormal',
              d['final_normal_position']['rmse'] if d['final_normal_position'] else None,'rejections',d['total_rejection_reasons'])
    print('Matched inputs:',invariants)


if __name__=='__main__':main()
