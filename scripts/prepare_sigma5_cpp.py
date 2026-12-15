"""Input preparation only. The C++ node never reads a reference trajectory."""
import json,sys,types,tempfile
from pathlib import Path
import numpy as np
import yaml
from scipy.spatial.transform import Rotation,Slerp
from prepare_hospital_radar_validation import digest

ROOT=Path(__file__).resolve().parents[1]


def prepare(plan_path,sequence,output,end=None,disable_radar=False):
    plan=json.loads(Path(plan_path).read_text());item=plan['sequences'][sequence]
    for key in ('map','calibration'):
        if digest(Path(plan[key]))!=plan[key+'_sha256']:raise ValueError('Hash mismatch '+key)
    ref=np.loadtxt(item['reference'],delimiter=',',skiprows=1);origin=float(item['reference_origin_s']);start=origin+5
    finish=min(origin+end if end is not None else ref[-1,0]-.2,ref[-1,0]-.2)
    if finish<=start:raise ValueError('Invalid interval')
    p=np.array([np.interp(start,ref[:,0],ref[:,j]) for j in (1,2,3)])
    v=np.array([(np.interp(start+.1,ref[:,0],ref[:,j])-np.interp(start-.1,ref[:,0],ref[:,j]))/.2 for j in (1,2,3)])
    q=Slerp(ref[:,0],Rotation.from_quat(ref[:,4:8]))(start).as_quat()
    ext=yaml.safe_load(Path(plan['calibration']).read_text())['lidar_extrinsics'][0]
    cache=ROOT/'outputs/sigma5_cpp_inputs';cache.mkdir(parents=True,exist_ok=True)
    binary=cache/(plan['map_sha256']+'.xyz_float64.bin')
    if not binary.exists():
        sys.modules['open3d.ml']=types.ModuleType('open3d.ml')
        import open3d as o3d
        xyz=np.asarray(o3d.io.read_point_cloud(plan['map']).points)
        if len(xyz)<100:raise ValueError('Missing map')
        with tempfile.NamedTemporaryFile(prefix='map_',suffix='.tmp',dir=cache,delete=False) as f:
            temporary=Path(f.name)
        np.asarray(xyz,dtype='<f8').tofile(temporary);temporary.replace(binary)
    output=Path(output).resolve()
    config=dict(output=str(output),map_binary=str(binary),origin=origin,start=start,end=float(finish),
        p=p.tolist(),v=v.tolist(),q=q.tolist(),radar_R=plan['radar_to_body_R'],radar_T=plan['radar_to_body_T'],
        radar_offset=plan['radar_time_offset_s'],lidar_R=Rotation.from_matrix(np.array(ext['R']).reshape(3,3)).as_matrix().tolist(),
        lidar_T=ext['T'],lidar_offset=ext['time_offset_s'],disable_radar_speed=disable_radar)
    settings=dict(algorithm='C++ port of sigma5 15-state ESKF + fixed-map point-to-point ICP',
        plan=str(Path(plan_path).resolve()),sequence=sequence,reference_origin_s=origin,reference=item['reference'],
        reference_sha256=digest(Path(item['reference'])),start_relative_s=5,end_relative_s=float(finish-origin),
        radar_sigma_xyz_mps=[.5,.5,5.],radar_speed_enabled=not disable_radar,radar_used_all_intervals=not disable_radar,
        innovation_gate='nis_angle15',map=plan['map'],map_sha256=plan['map_sha256'],calibration_sha256=plan['calibration_sha256'],
        initialization='Reference p/q and centered +/-0.1s velocity once at +5s; zero IMU biases',
        lidar_processing='~1Hz; stride6; voxel0.2; estimated-history deskew; ICP30 iterations, radius1m',
        timestamp_reorder_hold_s=.25,lidar_priority_enabled=False,
        radar_numeric_precision='float32 normalization/residuals/weights/output, double DGELSD solve, matching system NumPy baseline',
        executable_sha256=digest(ROOT/'cpp_localization/build/sigma5_node'),
        source_sha256={str(f):digest(f) for f in sorted((ROOT/'cpp_localization').rglob('*')) if f.is_file() and 'build' not in f.parts},
        map_binary_sha256=digest(binary),
        caveats=['Reference is not independent GT; initialization supplied, not global localization.',
            'Original provisional noise/covariance, quality and NIS gates retained.',
            'C++ point-to-point ICP reproduces Open3D 0.19 voxel origin, Umeyama, nearest-radius and convergence logic; not linked to Open3D.',
            'Floating-point and correspondence accumulation order can differ between implementations.',
            'Python prepares inputs and evaluates results; all online filtering, IRLS, deskew, ICP and ROS2 scheduling are C++.'])
    (output/'cpp_config.json').write_text(json.dumps(config,indent=2)+'\n')
    (output/'settings.json').write_text(json.dumps(settings,indent=2)+'\n')
    return output/'cpp_config.json'
