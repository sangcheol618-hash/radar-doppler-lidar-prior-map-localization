#!/usr/bin/env python3
"""Pinned paper experiment: Doppler ON/OFF; Radar-map registration disabled."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile
import numpy as np
from run_7e_cpp_fixed_suite import prepare, verify, digest, ROOT


def summarize(results):
    rows=[]
    for result in results:
        run=Path(result['run'])
        table=np.loadtxt(run/'trajectory_errors.csv',delimiter=',',skiprows=1)
        matches=json.loads((run/'matches.json').read_text())
        smoke=np.zeros(len(table),dtype=bool);recoveries=[]
        phases=result['phases']
        for i,phase in enumerate(phases):
            if phase['released_smoke_state']!=1:continue
            smoke|=(table[:,0]>=phase['start_s'])&(table[:,0]<phase['end_s'])
            if i+1>=len(phases) or phases[i+1]['released_smoke_state']!=0:continue
            normal=phases[i+1];start=normal['start_s'];end=normal['end_s']
            attempts=[r for r in matches if start<=r['relative_s']<end]
            accepted=[r for r in attempts if r['accepted']]
            recoveries.append(dict(smoke_end_s=start,next_normal_end_s=end,
                next_normal_attempts=len(attempts),next_normal_accepted=len(accepted),
                first_lidar_reapproval_delay_s=accepted[0]['relative_s']-start if accepted else None,
                note='First accepted LiDAR update, not proof of accurate or stable recovery'))
        smoke&=table[:,6]>0
        rows.append(dict(name=result['name'],variant=result['variant'],run=result['run'],
            metrics=result['metrics'],delivery_valid=result['delivery_valid'],
            smoke_position_rmse_m=float(np.sqrt(np.mean(table[smoke,1]**2))) if smoke.any() else None,
            smoke_position_max_m=float(np.max(table[smoke,1])) if smoke.any() else None,
            smoke_orientation_rmse_deg=float(np.sqrt(np.mean(table[smoke,2]**2))) if smoke.any() else None,
            lidar_reapproval=recoveries))
    return dict(rows=rows,independent_gt=False,posthoc_alignment=False,
        comparison='Same C++ filter, initialization, IMU model, LiDAR map/matching/gates. Only Doppler update enabled/disabled.',
        radar_map_enabled=False,limitations=[
            'OFF is an internal Radar ablation, not a tuned external LiDAR-IMU benchmark.',
            'Method-generated reference; initialization supplied once at +5s.',
            'Mapping Clean Data3 is a consistency check only.',
            'Released smoke labels categorize evaluation; not used for switching.',
            'No LiDAR reapproval is censored at end of next normal segment; do not report zero delay.'])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('protocol',type=Path)
    parser.add_argument('--prepare',action='store_true')
    parser.add_argument('--check-only',action='store_true')
    parser.add_argument('--summarize',type=Path,help='Rebuild summary of an existing completed/partial batch without playback')
    args=parser.parse_args();path=args.protocol.resolve()
    if args.summarize:
        results=json.loads((args.summarize/'results.json').read_text())
        (args.summarize/'summary.json').write_text(json.dumps(summarize(results),indent=2)+'\n');return
    if args.prepare:
        prepare(path)
        protocol=json.loads(path.read_text())
        for key in ['radar_pose_std_m','radar_pose_std_deg','radar_window_s','radar_voxel_m',
                    'radar_cutoff_m','radar_max_iterations','radar_min_inliers','radar_min_fitness',
                    'radar_max_rmse_m','fallback']:
            protocol.pop(key,None)
        protocol['sha256'].pop(str(ROOT/'outputs/hospital_radar_map_layers_v1/radar_repeated.pcd'))
        protocol['sha256'][str(Path(__file__).resolve())]=digest(Path(__file__))
        protocol['sha256'][str(ROOT/'scripts/run_7e_paper_suite.sh')]=digest(ROOT/'scripts/run_7e_paper_suite.sh')
        protocol.update(method='C++ ESKF: IMU propagation + valid LiDAR prior-map poses; optional Radar Doppler only',
            radar_map_enabled=False,variants=['doppler_on','doppler_off'],
            mapping_consistency_variant='doppler_on',
            baseline_scope='Same estimator with Doppler disabled, not IMU-only for the full sequence')
        protocol['sensor_duration_s']=sum(r['duration_s']*(1 if r['sequence']=='clean' else 2) for r in protocol['cases'])
        path.write_text(json.dumps(protocol,indent=2)+'\n')
        print('Paper suite: 9 runs, radar map OFF. Playback at rate0.5:',round(protocol['sensor_duration_s']/30,1),'min + overhead')
        verify(protocol);return
    protocol=json.loads(path.read_text());verify(protocol)
    if args.check_only:
        print('PASS: frozen code, plans, inputs and binary; 9 runs configured; no playback started');return
    if protocol.get('radar_map_enabled') is not False:raise ValueError('Expected Radar-map-disabled protocol')
    rate=float(os.environ.get('PLAYBACK_RATE','.5'))
    if not 0<rate<=1:raise ValueError('Invalid playback rate')
    batch=Path(tempfile.mkdtemp(prefix='batch_',dir=path.parent))
    (batch/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    print('Paper batch:',batch,flush=True)
    print('Sequential playback:',round(protocol['sensor_duration_s']/rate/60,1),'min + overhead',flush=True)
    results=[]
    for case in protocol['cases']:
        variants=['doppler_on'] if case['sequence']=='clean' else protocol['variants']
        for variant in variants:
            verify(protocol)
            destination=batch/(case['sequence']+'_'+variant);destination.mkdir()
            command=['bash','scripts/run_sigma5_bag.sh',case['sequence'],'--cpp',
                     '--input-plan',case['plan'],'--result-root',str(destination/'runs')]
            if variant=='doppler_off':command.append('--disable-radar-speed')
            env=dict(os.environ,PLAYBACK_RATE=str(rate),LOCALIZATION_DOMAIN_ID=os.environ.get('LOCALIZATION_DOMAIN_ID','94'))
            print('Starting:',case['name'],variant,flush=True)
            with (destination/'runner.log').open('w') as log:
                subprocess.run(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
            runs=[p for p in (destination/'runs').iterdir() if (p/'evaluation.json').exists()]
            if len(runs)!=1:raise RuntimeError('Expected one result')
            run=runs[0];evaluation=json.loads((run/'evaluation.json').read_text())
            runtime=evaluation['runtime'];settings=json.loads((run/'settings.json').read_text())
            if runtime['radar_map_attempts']!=0 or runtime['radar_map_accepted']!=0:raise RuntimeError('Radar-map unexpectedly active')
            if settings['radar_speed_enabled']!=(variant=='doppler_on'):raise RuntimeError('Doppler variant mismatch')
            valid=runtime['completed'] and not any(runtime['missing_from_bag_counts'].values()) and not any(runtime['late_discarded'].values()) and runtime['unprocessed_queue_events']==0
            result=dict(name=case['name'],sequence=case['sequence'],variant=variant,run=str(run),
                metrics=evaluation['metrics'],phases=evaluation['phases'],runtime=runtime,delivery_valid=valid)
            results.append(result)
            (batch/'results.json').write_text(json.dumps(results,indent=2)+'\n')
            (batch/'summary.json').write_text(json.dumps(summarize(results),indent=2)+'\n')
            print('Completed:',case['name'],variant,
                  f"{result['metrics']['ate_position_m']['rmse']:.3f}m / {result['metrics']['ate_orientation_deg']['rmse']:.2f}deg; valid={valid}",flush=True)
            if not valid:raise RuntimeError('Delivery invalid; inspect logs before proceeding')
    print('All 9 runs completed:',batch/'summary.json',flush=True)


if __name__=='__main__':main()
