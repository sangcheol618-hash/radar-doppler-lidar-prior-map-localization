#!/usr/bin/env python3
"""Prepare or run five 7E sequences under one pinned C++ method."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import yaml

ROOT=Path(__file__).resolve().parents[1]


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def prepare(path):
    if path.exists():raise FileExistsError('Protocol already exists; do not overwrite a frozen protocol')
    path.parent.mkdir(parents=True,exist_ok=True)
    old=ROOT/'outputs/7e_fixed_suite_v1/batch_vv_plde1'
    cases=[('Clean Data3 (mapping sequence)','clean','clean_plan.json'),
           ('Clean Data2','clean_data2','clean_data2_plan.json'),
           ('Smoke18','smoke18','smoke18_plan.json'),
           ('Smoke19','additional_data19_2025-10-08-17-32-24','additional_data19_2025-10-08-17-32-24_plan.json'),
           ('Smoke20','smoke20','smoke20_plan.json')]
    pinned={}
    for relative in ['cpp_localization/build/sigma5_node','scripts/run_sigma5_bag.sh',
                     'scripts/run_sigma5_bag.py','scripts/prepare_sigma5_cpp.py',
                     'scripts/evaluate_live_sigma5.py','scripts/run_7e_cpp_fixed_suite.py',
                     'outputs/hospital_radar_map_layers_v1/radar_repeated.pcd']:
        p=ROOT/relative;pinned[str(p)]=digest(p)
    records=[]
    for name,key,filename in cases:
        plan=json.loads((old/filename).read_text())
        frozen=path.parent/(path.stem+'_'+filename)
        if frozen.exists():raise FileExistsError(frozen)
        frozen.write_text(json.dumps(plan,indent=2)+'\n')
        pinned[str(frozen.resolve())]=digest(frozen)
        for field in ['map','calibration']:
            p=Path(plan[field]);pinned[str(p)]=digest(p)
            if pinned[str(p)]!=plan[field+'_sha256']:raise ValueError('Plan hash mismatch: '+field)
        item=next(iter(plan['sequences'].values()))
        ref=Path(item['reference']);pinned[str(ref)]=digest(ref)
        if item.get('reference_sha256') and pinned[str(ref)]!=item['reference_sha256']:raise ValueError('Reference hash mismatch')
        metadata=ROOT/'outputs/sigma5_bag_inputs'/key/'ros2_bag_with_radar/metadata.yaml'
        if not metadata.exists():raise FileNotFoundError('Prepare ROS2 conversion first: '+str(metadata))
        pinned[str(metadata)]=digest(metadata)
        duration=yaml.safe_load(metadata.read_text())['rosbag2_bagfile_information']['duration']['nanoseconds']/1e9
        bag=Path(item['bag']);stat=bag.stat()
        records.append(dict(name=name,sequence=key,plan=str(frozen.resolve()),duration_s=duration,
                            source_bag=str(bag),source_bag_bytes=stat.st_size,source_bag_mtime_ns=stat.st_mtime_ns))
    protocol=dict(method='C++ sigma5 ESKF + Radar Doppler + LiDAR-map ICP + legacy repeated-Radar-map ICP fallback',
        radar_velocity_sigma_xyz_mps=[.5,.5,5.],radar_pose_std_m=.1,radar_pose_std_deg=2,
        radar_window_s=1.,radar_voxel_m=.25,radar_cutoff_m=.5,radar_max_iterations=100,
        radar_min_inliers=20,radar_min_fitness=.3,radar_max_rmse_m=.3,
        nis_threshold=22.4577444848253,rotation_guard_deg=15,
        fallback='Radar-map attempt ~1Hz only when latest LiDAR update failed or is older than 1.5s',
        online_repeat_filter=False,added_pose_prior=False,multicandidate_matcher=False,
        per_sequence_tuning=False,posthoc_alignment=False,independent_gt=False,
        initialization='Reference p/q/v once at +5s; no reference use during tracking',
        clean_data3_note='Mapping-sequence consistency check, not independent generalization evidence',
        sensor_duration_s=sum(r['duration_s'] for r in records),cases=records,sha256=pinned)
    path.write_text(json.dumps(protocol,indent=2)+'\n')
    print('Prepared:',path)
    print('Sensor duration:',round(protocol['sensor_duration_s']/60,1),'min; rate0.5:',round(protocol['sensor_duration_s']/30,1),'min + overhead')


def verify(protocol):
    for path,expected in protocol['sha256'].items():
        if digest(path)!=expected:raise RuntimeError('Frozen input/code changed: '+path)
    for r in protocol['cases']:
        stat=Path(r['source_bag']).stat()
        if stat.st_size!=r['source_bag_bytes'] or stat.st_mtime_ns!=r['source_bag_mtime_ns']:
            raise RuntimeError('Source bag changed: '+r['source_bag'])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('protocol',type=Path)
    parser.add_argument('--prepare',action='store_true')
    args=parser.parse_args();path=args.protocol.resolve()
    if args.prepare:prepare(path);return
    protocol=json.loads(path.read_text());verify(protocol)
    rate=float(os.environ.get('PLAYBACK_RATE','.5'))
    if not 0<rate<=1:raise ValueError('PLAYBACK_RATE must be in (0,1]')
    batch=Path(tempfile.mkdtemp(prefix='batch_',dir=path.parent))
    (batch/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    results=[]
    print('Batch:',batch,flush=True)
    print('Sequential replay about',round(protocol['sensor_duration_s']/rate/60,1),'min + overhead',flush=True)
    for case in protocol['cases']:
        verify(protocol)
        destination=batch/case['sequence'];destination.mkdir()
        env=dict(os.environ,PLAYBACK_RATE=str(rate),LOCALIZATION_DOMAIN_ID=os.environ.get('LOCALIZATION_DOMAIN_ID','94'))
        command=['bash','scripts/run_sigma5_bag.sh',case['sequence'],'--cpp','--cpp-radar-map',
                 '--input-plan',case['plan'],'--result-root',str(destination/'runs')]
        print('Starting:',case['name'],flush=True)
        with (destination/'runner.log').open('w') as log:
            subprocess.run(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        runs=[p for p in (destination/'runs').iterdir() if (p/'evaluation.json').exists()]
        if len(runs)!=1:raise RuntimeError('Expected one completed result')
        evaluation=json.loads((runs[0]/'evaluation.json').read_text());runtime=evaluation['runtime']
        valid=runtime['completed'] and not any(runtime['missing_from_bag_counts'].values()) and not any(runtime['late_discarded'].values())
        result=dict(name=case['name'],sequence=case['sequence'],run=str(runs[0]),delivery_valid=valid,
                    metrics=evaluation['metrics'],phases=evaluation['phases'],runtime=runtime)
        results.append(result);(batch/'results.json').write_text(json.dumps(results,indent=2)+'\n')
        print('Completed:',case['name'],f"{result['metrics']['ate_position_m']['rmse']:.3f}m / {result['metrics']['ate_orientation_deg']['rmse']:.2f}deg; Radar-map {runtime['radar_map_accepted']}/{runtime['radar_map_attempts']}; delivery valid={valid}",flush=True)
        if not valid:raise RuntimeError('Delivery check failed; inspect completed result before continuing')
    print('All five completed:',batch/'results.json',flush=True)


if __name__=='__main__':main()
