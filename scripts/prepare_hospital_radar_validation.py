#!/usr/bin/env python3
"""Extract radar/IMU inputs and freeze an offline validation plan, not localization."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import yaml
from rosbags.highlevel import AnyReader

ROOT=Path(__file__).resolve().parents[1]


def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()


def radar_points(msg):
    fields={f.name:f for f in msg.fields};names=['x','y','z','intensity','velocity']
    if msg.is_bigendian or any(n not in fields or fields[n].datatype!=7 or fields[n].count!=1 for n in names):
        raise ValueError('Unexpected radar layout; refusing guessed fields')
    dtype=np.dtype(dict(names=names,formats=['<f4']*5,offsets=[fields[n].offset for n in names],itemsize=msg.point_step))
    # Preserve organized clouds and padded rows too.
    a=np.ndarray((msg.height,msg.width),dtype=dtype,buffer=msg.data,strides=(msg.row_step,msg.point_step))
    return np.column_stack([a[n].ravel() for n in names])


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    calibration=ROOT/'dataset_tools/config/calib_config.yaml';cal=yaml.safe_load(calibration.read_text())
    radar=cal['radar_extrinsics'][0]
    R=np.array(radar['R']).reshape(3,3);u,_,vt=np.linalg.svd(R);R=u@np.diag([1,1,np.linalg.det(u@vt)])@vt
    sequences={
        'clean':('clean','data3_2025-10-08-15-31-15','hospital_clean_ue5xsba9'),
        'smoke':('smoke','data18_2025-10-08-17-30-04','hospital_smoke_data18_2dzgscc0')}
    plan=dict(status='prepared_not_validated',online_localization=False,
        calibration=str(calibration),calibration_sha256=digest(calibration),
        radar_to_body_R=R.tolist(),radar_to_body_T=radar['T'],radar_time_offset_s=radar['time_offset_s'],
        extrinsic_rotation_rounding_normalization_frobenius=float(np.linalg.norm(R-np.array(radar['R']).reshape(3,3))),
        time_convention='aligned radar header = raw header + offset; offset applied once',
        doppler=dict(sign_fit_clean_relative_s=[10,20],sign_candidates=[-1,1],
            unit_assumption='velocity treated as m/s provisionally; validate scale against clean reference',
            ransac_threshold_mps=.3,ransac_trials=100,min_points=6,max_design_condition=300,
            reference_velocity_window_s=1.,sign_scope='clean fit only; no per-smoke sign or time fitting'),
        registration=dict(centers_s={'clean':[15,25,100],'smoke':[28,35,42,60,90]},
            accumulation_s=[0,1,3],perturbations='identity; +/-0.5m xyz; +/-2m xy; +/-10deg yaw; +/-5deg roll/pitch',
            voxel_m=.2,correspondence_cutoffs_m=[2.,1.,.5],max_iterations=40,
            successful_return_translation_m=.25,successful_return_rotation_deg=5.,
            thresholds_role='preselected diagnostic tolerances, not optimized or proof of global uniqueness'),
        limitations=['References are not independent GT.',
            'Reference-assisted radar accumulation/initialization is an oracle geometry test, not online localization.',
            'Clean map/reference fixed transforms are inherited unchanged, not fitted using radar.',
            'Radar extrinsic covariance describes repeatability, not per-point noise.',
            'No raw ADC; no per-point radar timestamps or within-frame deskew.',
            'Doppler cannot be assumed to constrain all translation directions; rank/conditioning must be checked.'],
        sequences={})
    for key,(kind,name,reference_run) in sequences.items():
        folder=ROOT/'data/hospital'/kind/'20251008_7E'/name
        bags=sorted((folder/'bag').glob('*.bag'))
        if len(bags)!=1:raise ValueError(f'Expected one original bag: {folder}')
        ref=ROOT/'baselines/fastlio_icp/outputs'/reference_run/'reference.csv'
        reference=np.loadtxt(ref,delimiter=',',skiprows=1)
        times=[];counts=[];clouds=[];imus=[];frames=set();schema=None
        with AnyReader(bags) as reader:
            conns=[c for c in reader.connections if c.topic in ['/ti_mmwave/radar_scan_pcl_0','/imu/data']]
            if {c.topic for c in conns}!={'/ti_mmwave/radar_scan_pcl_0','/imu/data'}:raise ValueError('Missing sensor topic')
            for c,_,raw in reader.messages(connections=conns):
                m=reader.deserialize(raw,c.msgtype);stamp=m.header.stamp.sec+m.header.stamp.nanosec*1e-9
                if c.topic=='/imu/data':
                    imus.append([stamp,m.angular_velocity.x,m.angular_velocity.y,m.angular_velocity.z,
                        m.linear_acceleration.x,m.linear_acceleration.y,m.linear_acceleration.z])
                else:
                    p=radar_points(m);times.append(stamp);counts.append(len(p));clouds.append(p);frames.add(m.header.frame_id)
                    schema=[dict(name=f.name,offset=f.offset,datatype=f.datatype,count=f.count) for f in m.fields]
        order=np.argsort(times,kind='stable');clouds=[clouds[i] for i in order];counts=np.array(counts)[order]
        stamps=np.array(times)[order];imu=np.array(imus);imu=imu[np.argsort(imu[:,0],kind='stable')]
        if len(stamps)<2 or len(imu)<2 or np.any(np.diff(stamps)<=0) or np.any(np.diff(imu[:,0])<=0):
            raise ValueError('Insufficient/non-monotonic timestamps')
        cache=args.output/f'{key}_radar_imu.npz'
        np.savez_compressed(cache,raw_stamps=stamps,aligned_stamps=stamps+radar['time_offset_s'],
            offsets=np.r_[0,np.cumsum(counts)],points=np.concatenate(clouds),imu=imu,reference=reference)
        plan['sequences'][key]=dict(bag=str(bags[0]),bag_bytes=bags[0].stat().st_size,
            cache=str(cache.resolve()),cache_sha256=digest(cache),reference=str(ref),reference_sha256=digest(ref),
            reference_origin_s=float(reference[0,0]),radar_frames=len(stamps),imu_messages=len(imu),
            radar_frames_ids=sorted(frames),radar_fields=schema,radar_points_median=float(np.median(counts)),
            radar_points_min=int(counts.min()),radar_points_max=int(counts.max()),
            radar_rate_hz=float(1/np.median(np.diff(stamps))),
            raw_timestamp_range_s=[float(stamps[0]),float(stamps[-1])],
            imu_acceleration_norm_median=float(np.median(np.linalg.norm(imu[:,4:7],axis=1))))
        print(key,plan['sequences'][key]['radar_frames'],'radar frames; median points',float(np.median(counts)),flush=True)
    map_path=ROOT/'baselines/fastlio_icp/outputs/hospital_clean_ue5xsba9/map.pcd'
    smoke_map=ROOT/'baselines/fastlio_icp/outputs/hospital_smoke_data18_2dzgscc0/map.pcd'
    if digest(map_path)!=digest(smoke_map):raise ValueError('Clean and smoke use different fixed maps')
    plan.update(map=str(map_path),map_sha256=digest(map_path),map_frame='fixed gravity-aligned data3 map')
    (args.output/'plan.json').write_text(json.dumps(plan,indent=2))
    print('Prepared only:',args.output/'plan.json')


if __name__=='__main__':main()
