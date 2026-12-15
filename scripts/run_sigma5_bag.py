#!/usr/bin/env python3
"""Prepare three-topic Humble bags, replay, and evaluate the sigma5 adapter."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import numpy as np
import yaml
from prepare_hospital_radar_validation import digest

ROOT=Path(__file__).resolve().parents[1]
TOPICS=['/imu/data','/livox/lidar','/ti_mmwave/radar_scan_pcl_0']


def terminate(process):
    if process is not None and process.poll() is None:
        os.killpg(process.pid,signal.SIGINT)
        try:process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid,signal.SIGTERM);process.wait(timeout=10)


def prepare(sequence, input_plan=None):
    if input_plan is not None:
        plan=json.loads(input_plan.read_text());key=next(iter(plan['sequences']))
        if len(plan['sequences'])!=1:raise ValueError('Custom plan requires one sequence')
        item=dict(plan['sequences'][key])
    else:
        return prepare_existing(sequence)
    return convert_plan(sequence,plan,key,item)


def prepare_existing(sequence):
    filename='outputs/data20_fusion_inputs_v1/plan.json' if sequence=='smoke20' else 'outputs/hospital_radar_validation_inputs_v1/plan.json'
    plan=json.loads((ROOT/filename).read_text());key='clean' if sequence=='clean' else 'smoke'
    item=dict(plan['sequences'][key]);item['reference_kind']='mapping' if sequence=='clean' else 'public'
    if sequence=='clean_data2':
        folder=ROOT/'data/hospital/clean/20251008_7E/data2_2025-10-08-15-23-27'
        bags=list((folder/'bag').glob('*.bag'))
        if len(bags)!=1:raise ValueError('Expected one Data2 source bag')
        ref=ROOT/'baselines/fastlio_icp/outputs/hospital_clean_data2_oar598_h/reference.csv'
        settings=json.loads((ref.parent/'settings.json').read_text())
        if digest(Path(settings['map']))!=plan['map_sha256']:raise ValueError('Data2 uses a different map')
        item=dict(bag=str(bags[0]),reference=str(ref),reference_sha256=digest(ref),
            reference_origin_s=float(np.loadtxt(ref,delimiter=',',skiprows=1)[0,0]),reference_kind='public',
            alignment_description='Existing first_middle_geometry fixed transform; no new fitting')
        key='smoke'  # Adapter selection key only; no smoke labels or switching used.
    return convert_plan(sequence,plan,key,item)


def convert_plan(sequence,plan,key,item):
    plan['sequences']={key:item}
    base=ROOT/'outputs/sigma5_bag_inputs'/sequence;base.mkdir(parents=True,exist_ok=True)
    bag=base/'ros2_bag_with_radar'
    if not (bag/'metadata.yaml').exists():
        if bag.exists():raise ValueError('Incomplete conversion retained; inspect '+str(bag))
        print('Converting all three required topics:',sequence,flush=True)
        cmd=[sys.executable,'-m','rosbags.convert','--src',item['bag'],'--dst',str(bag),
             '--dst-storage','sqlite3','--dst-version','5','--dst-typestore','ros2_humble',
             '--include-topic',*TOPICS]
        subprocess.run(cmd,check=True,cwd=ROOT)
    meta=yaml.safe_load((bag/'metadata.yaml').read_text())['rosbag2_bagfile_information']
    counts={r['topic_metadata']['name']:r['message_count'] for r in meta['topics_with_message_count']}
    if set(counts)!=set(TOPICS) or min(counts.values())<1:raise ValueError('Converted bag missing sensor topics')
    (base/'plan.json').write_text(json.dumps(plan,indent=2))
    manifest=dict(sequence=sequence,source_bag=item['bag'],ros2_bag=str(bag),expected_topic_counts=counts,
        duration_s=meta['duration']['nanoseconds']/1e9,plan=str(base/'plan.json'),
        original_data_overwritten=False,storage='sqlite3',types='ROS2 Humble',
        source_bag_bytes=Path(item['bag']).stat().st_size if Path(item['bag']).exists() else None,  # source ROS1 bag optional once converted
        metadata_sha256=digest(bag/'metadata.yaml'))
    (base/'manifest.json').write_text(json.dumps(manifest,indent=2))
    return manifest,key


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('sequence')
    ap.add_argument('--input-plan',type=Path,help='One-sequence plan with frozen maps/calibration/reference')
    ap.add_argument('--result-root',type=Path)
    ap.add_argument('--prepare-only',action='store_true')
    ap.add_argument('--lidar-priority',action='store_true')
    ap.add_argument('--disable-radar-speed',action='store_true')
    ap.add_argument('--cpp',action='store_true',help='Use separately built C++ sigma5 baseline; Python default unchanged')
    ap.add_argument('--cpp-radar-map',action='store_true',help='Original repeated-map small_gicp ICP fallback in the C++ estimator')
    ap.add_argument('--radar-pose-z-std-m',type=float,default=.3)
    ap.add_argument('--end',type=float,help='Estimator end in reference-relative seconds; bag delivery remains complete')
    args=ap.parse_args()
    if args.cpp and args.lidar_priority:ap.error('C++ port covers Doppler-only baseline, not experimental Radar-map poses')
    if args.cpp_radar_map and not args.cpp:ap.error('--cpp-radar-map requires --cpp')
    if not np.isfinite(args.radar_pose_z_std_m) or args.radar_pose_z_std_m <= 0:
        ap.error('--radar-pose-z-std-m must be positive and finite')
    if not args.lidar_priority and args.radar_pose_z_std_m != .3:
        ap.error('--radar-pose-z-std-m requires --lidar-priority')
    rate=float(os.environ.get('PLAYBACK_RATE','0.5'))
    if not 0<rate<=1:raise ValueError('PLAYBACK_RATE must be in (0,1]')
    if not args.input_plan and args.sequence not in ['clean','clean_data2','smoke18','smoke20']:
        ap.error('Custom sequence requires --input-plan')
    if not args.sequence.replace('_','').replace('-','').isalnum():ap.error('Unsafe sequence identifier')
    manifest,key=prepare(args.sequence,args.input_plan)
    if args.prepare_only:
        print('Prepared, no localization executed:',manifest['plan']);return
    parent=args.result_root or ROOT/('outputs/lidar_priority_live_bag' if args.lidar_priority else 'outputs/sigma5_live_bag');parent.mkdir(parents=True,exist_ok=True)
    out=Path(tempfile.mkdtemp(prefix=args.sequence+'_',dir=parent))
    (out/'input_manifest.json').write_text(json.dumps(manifest,indent=2))
    env=dict(os.environ,OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    node=player=None
    print('Output:',out,flush=True)
    print(f'Bag duration {manifest["duration_s"]:.1f}s; playback about {manifest["duration_s"]/rate/60:.1f}min; no RViz.',flush=True)
    try:
        with (out/'node.log').open('w') as log,(out/'player.log').open('w') as playerlog:
            command=[sys.executable,str(ROOT/'scripts/live_prior_map_sigma5.py'),
                '--plan',manifest['plan'],'--sequence',key,'--output',str(out)]
            if args.lidar_priority:command.append('--lidar-priority')
            if args.disable_radar_speed:command.append('--disable-radar-speed')
            command.extend(['--radar-pose-z-std-m',str(args.radar_pose_z_std_m)])
            if args.end is not None:command.extend(['--end',str(args.end)])
            if args.cpp:
                from prepare_sigma5_cpp import prepare as prepare_cpp
                binary=ROOT/'cpp_localization/build/sigma5_node'
                if not binary.exists():raise RuntimeError('Build cpp_localization first')
                config=prepare_cpp(manifest['plan'],key,out,args.end,args.disable_radar_speed,args.cpp_radar_map)
                command=[str(binary),'--config',str(config)]
            node=subprocess.Popen(command,cwd=ROOT,env=env,
                stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            deadline=time.monotonic()+60
            while not (out/'READY').exists():
                if node.poll() is not None:raise RuntimeError('Node initialization failed; see node.log')
                if time.monotonic()>deadline:raise RuntimeError('Node initialization timed out')
                time.sleep(.1)
            time.sleep(2)  # Discovery before first sensor message.
            player=subprocess.Popen(['ros2','bag','play',manifest['ros2_bag'],'--clock','--rate',str(rate),
                '--topics',*TOPICS],cwd=ROOT,env=env,stdout=playerlog,stderr=subprocess.STDOUT,start_new_session=True)
            while player.poll() is None:
                if node.poll() is not None:raise RuntimeError('Estimator exited during playback; see node.log')
                time.sleep(.2)
            if player.returncode!=0:raise RuntimeError('Bag playback failed; see player.log')
            # Wait for queued DDS delivery rather than treating player exit as sensor EOF.
            receive_deadline=time.monotonic()+30
            while time.monotonic()<receive_deadline:
                progress=out/'progress.json'
                if progress.exists():
                    received=json.loads(progress.read_text())['received_messages']
                    # Progress is written every 100 IMUs; allow its reporting granularity.
                    if received['imu']>=manifest['expected_topic_counts']['/imu/data']-100:
                        time.sleep(3);break
                if node.poll() is not None:raise RuntimeError('Estimator failed while draining received messages')
                time.sleep(.2)
            (out/'BAG_FINISHED').touch()
            deadline=time.monotonic()+120
            while node.poll() is None:
                if time.monotonic()>deadline:raise RuntimeError('Estimator backlog did not drain within 120s')
                time.sleep(.2)
            if node.returncode!=0:raise RuntimeError('Estimator failed; see node.log/runtime.json')
        subprocess.run([sys.executable,str(ROOT/'scripts/evaluate_live_sigma5.py'),str(out)],cwd=ROOT,env=env,check=True)
        print('Finished:',out,flush=True)
    finally:
        terminate(player);terminate(node)


if __name__=='__main__':main()
