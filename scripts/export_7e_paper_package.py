#!/usr/bin/env python3
"""Export paper tables and text-free, data-derived PNG/SVG panels for PPT."""
import argparse,csv,hashlib,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter

ROOT=Path(__file__).resolve().parents[1]
ON='#0072B2';OFF='#D55E00';REF='#333333';SMOKE='#999999'


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_csv(path,rows):
    if not rows:return
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=keys);writer.writeheader()
        writer.writerows([{k:('' if r.get(k) is None else r.get(k)) for k in keys} for r in rows])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    tables=args.output/'tables';figures=args.output/'figures';data=args.output/'plot_data'
    for p in [tables,figures,data]:p.mkdir()
    results=json.loads((args.batch/'results.json').read_text())
    summary=json.loads((args.batch/'summary.json').read_text())
    analyses=json.loads((ROOT/'outputs/paper_suite_analysis_v1/batch_report.json').read_text())
    protocol=json.loads((args.batch/'protocol.json').read_text())
    methods=[];full=[];phase_rows=[];recovery=[];runtime_rows=[];segments=[];dataset=[]
    for case in protocol['cases']:
        plan=json.loads(Path(case['plan']).read_text());item=next(iter(plan['sequences'].values()))
        run=next(x for x in results if x['sequence']==case['sequence'])
        settings=json.loads((Path(run['run'])/'settings.json').read_text())
        dataset.append(dict(sequence=case['name'],role='mapping_consistency_only' if case['sequence']=='clean' else 'held_out_localization',
            bag_duration_s=case['duration_s'],start_relative_s=settings['start_relative_s'],
            estimator_end_relative_s=settings['end_relative_s'],
            compared_start_s=run['metrics']['compared_interval_s'][0],compared_end_s=run['metrics']['compared_interval_s'][1],
            source_bag=item['bag'],reference=item['reference'],reference_kind=item.get('reference_kind'),
            reference_sha256=settings['reference_sha256'],map_sha256=settings['map_sha256'],
            calibration_sha256=settings['calibration_sha256']))
    for result in results:
        name=result['name'];variant=result['variant'];metrics=result['metrics'];run=Path(result['run'])
        item=next(r for r in summary['rows'] if r['name']==name and r['variant']==variant)
        detailed=next(r for r in analyses['details'] if r['name']==name and r['variant']==variant)
        p=metrics['ate_position_m'];q=metrics['ate_orientation_deg']
        row=dict(sequence=name,variant=variant,mapping_sequence=name.startswith('Clean Data3'),
            position_ate_rmse_m=p['rmse'],position_median_m=p['median'],position_p95_m=p['p95'],position_max_m=p['max'],
            orientation_ate_rmse_deg=q['rmse'],orientation_median_deg=q['median'],orientation_p95_deg=q['p95'],orientation_max_deg=q['max'],
            endpoint_position_error_m=metrics['endpoint_error_m'],samples=p['samples'])
        for lag in ['1','5']:
            r=metrics['rpe_seconds'][lag]
            row[f'rpe_{lag}s_translation_rmse_m']=r['translation_m']['rmse']
            row[f'rpe_{lag}s_rotation_rmse_deg']=r['rotation_deg']['rmse']
        full.append(row)
        for phase in detailed['phases']:
            phase_rows.append(dict(sequence=name,variant=variant,start_s=phase['start_s'],end_s=phase['end_s'],
                smoke_state=phase['released_smoke_state'],position_rmse_m=phase['position_m']['rmse'],
                position_max_m=phase['position_m']['max'],orientation_rmse_deg=phase['orientation_deg']['rmse'],
                endpoint_position_error_m=phase['endpoint_error_m'],lidar_attempts=phase['icp_attempts'],
                lidar_accepted=phase['icp_accepted'],quality_pass=phase['quality_pass'],
                quality_rejected=phase['rejection_reasons'].get('quality_gate',0),
                insufficient_points=phase['rejection_reasons'].get('too_few_points',0),
                nis_rejected=phase['rejection_reasons'].get('innovation_nis',0)))
            if variant=='doppler_on':segments.append(dict(sequence=name,start_s=phase['start_s'],end_s=phase['end_s'],smoke_state=phase['released_smoke_state']))
        for index,r in enumerate(item['lidar_reapproval'],1):
            recovery.append(dict(sequence=name,variant=variant,event=index,
                smoke_end_s=r['smoke_end_s'],next_normal_end_s=r['next_normal_end_s'],
                first_lidar_reapproval_delay_s=r['first_lidar_reapproval_delay_s'],
                reapproval_observed=r['first_lidar_reapproval_delay_s'] is not None,
                accepted=r['next_normal_accepted'],attempts=r['next_normal_attempts']))
        rt=result['runtime'];runtime_rows.append(dict(sequence=name,variant=variant,
            icp_attempts=rt['icp_attempts'],icp_accepted=rt['icp_accepted'],radar_updates=rt['radar_updates'],
            radar_map_attempts=rt['radar_map_attempts'],radar_map_accepted=rt['radar_map_accepted'],
            missing_imu=rt['missing_from_bag_counts']['imu'],missing_lidar=rt['missing_from_bag_counts']['lidar'],missing_radar=rt['missing_from_bag_counts']['radar'],
            late_imu=rt['late_discarded']['imu'],late_lidar=rt['late_discarded']['lidar'],late_radar=rt['late_discarded']['radar'],
            wall_seconds=rt['wall_seconds'],processing_p95_s=rt['processing_wall_p50_p95_max_s'][1],
            clock_lag_p95_s=rt['clock_lag_p50_p95_max_s'][1],delivery_valid=result['delivery_valid']))
    write_csv(tables/'01_dataset.csv',dataset)
    write_csv(tables/'02_proposed_full_trajectory.csv',[r for r in full if r['variant']=='doppler_on'])
    write_csv(tables/'03_doppler_ablation.csv',[r for r in full if not r['mapping_sequence']])
    smoke_rows=[]
    for r in summary['rows']:
        if r['smoke_position_rmse_m'] is not None:
            smoke_rows.append(dict(sequence=r['name'],variant=r['variant'],position_rmse_m=r['smoke_position_rmse_m'],
                position_max_m=r['smoke_position_max_m'],orientation_rmse_deg=r['smoke_orientation_rmse_deg']))
    write_csv(tables/'04_smoke_only.csv',smoke_rows)
    write_csv(tables/'05_phase_breakdown.csv',phase_rows)
    write_csv(tables/'06_lidar_reapproval.csv',recovery)
    write_csv(tables/'07_delivery_runtime.csv',runtime_rows)
    write_csv(tables/'08_label_segments.csv',segments)
    parameters=[('Radar velocity std XYZ','0.5,0.5,5.0','m/s','fixed provisional diagonal measurement noise'),
        ('LiDAR pose position std','0.1','m','fixed provisional isotropic measurement noise'),
        ('LiDAR pose orientation std','2','deg','fixed provisional isotropic measurement noise'),
        ('Radar/LiDAR point range','0.5 to 30','m','valid point filtering'),
        ('Radar IRLS epsilon','1e-5','m/s residual numeric stabilizer','w=1/(abs(residual)+epsilon)'),
        ('Radar IRLS max iterations','1000','iterations','convergence required'),
        ('Radar IRLS convergence','1e-6*(1+norm(v))','m/s','velocity increment criterion'),
        ('Radar inlier residual','0.3','m/s','diagnostic inliers, strict less-than'),
        ('Radar minimum points/inliers','8','points','rank and geometry gates additionally applied'),
        ('Radar inlier design condition max','10','dimensionless','singular-value ratio, not squared information condition'),
        ('LiDAR subsampling stride','6','valid points','before deskew'),
        ('LiDAR source/map voxel','0.2','m','centroid voxel downsample'),
        ('LiDAR ICP cutoff','1.0','m','strict nearest-neighbor radius'),
        ('LiDAR ICP max iterations','30','iterations','point-to-point Umeyama'),
        ('LiDAR ICP convergence','1e-6','fitness and RMSE differences','both required; convergence flag not a separate acceptance gate'),
        ('LiDAR min correspondences','20','points','quality gate'),
        ('LiDAR min fitness','0.3','fraction','matched / downsampled query points'),
        ('LiDAR max supported RMSE','0.3','m','inlier-only residual'),
        ('Pose NIS maximum','22.4577444848253','dimensionless','6-dimensional residual'),
        ('Pose rotation increment maximum','15','deg','linearization safeguard'),
        ('Sensor-time reorder buffer','0.25','s','future IMU interpolation; not zero-latency'),
        ('Radar timestamp offset','-0.1','s','official configuration; applied once'),
        ('Gravity magnitude','9.81','m/s^2','fixed world Z down'),
        ('Bag playback rate','0.5','relative speed','not sensor frequency; not proof of 1x realtime'),
        ('Initial reference-relative time','5','s','reference p/q/v provided once')]
    write_csv(tables/'09_parameters.csv',[dict(parameter=a,value=b,unit=c,note=d) for a,b,c,d in parameters])
    mechanism=json.loads((ROOT/'outputs/paper_suite_analysis_v1/smoke18_off_mechanism.json').read_text())
    write_csv(tables/'10_smoke18_update_diagnostic.csv',[dict(stage=k,**{a:b for a,b in v.items() if not isinstance(b,list)},
        position_std_x_m=v['position_std_m'][0],position_std_y_m=v['position_std_m'][1],position_std_z_m=v['position_std_m'][2])
        for k,v in mechanism['before_after'].items()])
    write_csv(tables/'11_smoke18_counterfactual_diagnostic.csv',[dict(condition=k,**v) for k,v in mechanism['counterfactual_metrics'].items()])
    manifest=dict(colors=dict(proposed_on=ON,internal_ablation_off=OFF,reference=REF,smoke=SMOKE),
        figures=[],batch=str(args.batch.resolve()),figure_rule='NO text, labels, titles, legends, numbers, annotations inside assets',
        recommended_main=['trajectory_xy_Smoke18','trajectory_xy_Smoke19','trajectory_xy_Smoke20',
            'on_position_Smoke18','on_position_Smoke19','on_position_Smoke20',
            'ablation_position_log_Smoke18','ablation_position_log_Smoke19','ablation_position_log_Smoke20'],
        caution='All trajectories/errors against non-independent method-generated reference. OFF log panels include capture loss and false-update amplification.')
    def canvas():
        fig=plt.figure(figsize=(7,3.5));ax=fig.add_axes([.06,.08,.91,.88])
        for spine in ax.spines.values():spine.set_color('#707070')
        ax.xaxis.set_major_formatter(NullFormatter());ax.yaxis.set_major_formatter(NullFormatter())
        ax.xaxis.set_minor_formatter(NullFormatter());ax.yaxis.set_minor_formatter(NullFormatter())
        ax.tick_params(labelbottom=False,labelleft=False,length=4,color='#707070')
        ax.grid(alpha=.18,color='#707070');return fig,ax
    def shade(ax,name):
        spans=[r for r in segments if r['sequence']==name and r['smoke_state']==1]
        for r in spans:ax.axvspan(r['start_s'],r['end_s'],color=SMOKE,alpha=.18,lw=0)
        return spans
    def save(fig,ax,name,meaning,spans=None,extra=None):
        # Check all Matplotlib text artists, including scientific offset strings.
        ax.xaxis.offsetText.set_visible(False);ax.yaxis.offsetText.set_visible(False)
        fig.savefig(figures/(name+'.png'),dpi=300,transparent=True)
        fig.savefig(figures/(name+'.svg'),transparent=True)
        svg=(figures/(name+'.svg')).read_text()
        if '<text' in svg:raise RuntimeError('Unexpected figure text: '+name)
        manifest['figures'].append(dict(file_png=name+'.png',file_svg=name+'.svg',meaning=meaning,
            x_limits=list(ax.get_xlim()),y_limits=list(ax.get_ylim()),x_scale=ax.get_xscale(),y_scale=ax.get_yscale(),
            x_tick_positions=ax.get_xticks().tolist(),y_tick_positions=ax.get_yticks().tolist(),
            smoke_intervals=spans or [],**(extra or {})))
        plt.close(fig)
    for name in ['Clean Data2','Smoke18','Smoke19','Smoke20']:
        entries=[r for r in results if r['name']==name];slug=name.replace(' ','_')
        on=next(r for r in entries if r['variant']=='doppler_on')
        tables_by_variant={r['variant']:np.loadtxt(Path(r['run'])/'trajectory_errors.csv',delimiter=',',skiprows=1) for r in entries}
        t=tables_by_variant['doppler_on'];xend=np.ceil(max(v[-1,0] for v in tables_by_variant.values())/10)*10
        for column,label,ymax in [(1,'position',3.5 if name.startswith('Smoke') else .6),
                                 (2,'orientation',15 if name.startswith('Smoke') else 6)]:
            fig,ax=canvas();spans=shade(ax,name);ax.plot(t[:,0],t[:,column],c=ON,lw=1.7)
            ax.set_xlim(0,xend);ax.set_ylim(0,ymax)
            save(fig,ax,'on_'+label+'_'+slug,'Proposed only '+label+' reference error versus reference-relative seconds',spans)
        fig,ax=canvas();spans=shade(ax,name)
        for variant,v in tables_by_variant.items():ax.plot(v[:,0],v[:,1],c=ON if variant=='doppler_on' else OFF,lw=1.6)
        ax.set_xlim(0,xend);ax.set_yscale('log');ax.set_ylim(.01,2000 if name.startswith('Smoke') else 1.)
        save(fig,ax,'ablation_position_log_'+slug,'ON/OFF position error [m], log Y; gray smoke labels',spans)
        fig,ax=canvas();spans=shade(ax,name)
        for variant,v in tables_by_variant.items():ax.plot(v[:,0],v[:,2],c=ON if variant=='doppler_on' else OFF,lw=1.3)
        ax.set_xlim(0,xend);ax.set_ylim(0,20 if name.startswith('Smoke') else 8)
        save(fig,ax,'ablation_orientation_'+slug,'ON/OFF orientation error [deg], linear Y',spans)
        fig,ax=canvas();spans=shade(ax,name)
        for variant,r in [(r['variant'],r) for r in entries]:
            matches=json.loads((Path(r['run'])/'matches.json').read_text());y=1 if variant=='doppler_on' else 0
            for accepted,marker,color in [(False,'x','#999999'),(True,'o',ON if y else OFF)]:
                times=[m['relative_s'] for m in matches if m['accepted']==accepted]
                ax.scatter(times,np.full(len(times),y),s=18,marker=marker,c=color,linewidths=.8)
        ax.set_xlim(0,xend);ax.set_ylim(-.5,1.5);ax.set_yticks([0,1])
        save(fig,ax,'lidar_approval_'+slug,'LiDAR approval events: upper ON, lower OFF; colored circles accepted, gray crosses rejected',spans)
        poses=np.loadtxt(Path(on['run'])/'poses.csv',delimiter=',',skiprows=1)
        poses=poses[np.r_[np.diff(poses[:,0])>0,True]]
        settings=json.loads((Path(on['run'])/'settings.json').read_text())
        cfg=json.loads((Path(on['run'])/'cpp_config.json').read_text())
        ref=np.loadtxt(settings['reference'],delimiter=',',skiprows=1)
        ref=ref[(ref[:,0]>=poses[0,0])&(ref[:,0]<=poses[-1,0])]
        cloud=np.fromfile(cfg['map_binary'],dtype='<f8').reshape(-1,3)
        lower=np.minimum(poses[:,1:4].min(0),ref[:,1:4].min(0))-3
        upper=np.maximum(poses[:,1:4].max(0),ref[:,1:4].max(0))+3
        crop=cloud[np.all((cloud>=lower)&(cloud<=upper),axis=1)]
        if len(crop)>30000:crop=crop[np.random.default_rng(0).choice(len(crop),30000,replace=False)]
        np.savez_compressed(data/(slug+'_trajectory.npz'),proposed=poses,reference=ref,map_visualization_sample=crop)
        for dims,suffix in [((0,1),'xy'),((0,2),'xz')]:
            fig,ax=canvas()
            ax.scatter(crop[:,dims[0]],crop[:,dims[1]],s=.4,c='#999999',alpha=.22,rasterized=True)
            ax.plot(ref[:,dims[0]+1],ref[:,dims[1]+1],c=REF,lw=2.,ls='--')
            ax.plot(poses[:,dims[0]+1],poses[:,dims[1]+1],c=ON,lw=1.3)
            ax.set_aspect('equal',adjustable='box')
            save(fig,ax,'trajectory_'+suffix+'_'+slug,'Map-frame '+suffix.upper()+' projection [m]: reference dashed dark, proposed blue, LiDAR background gray',extra=dict(map_visualization_points=len(crop),map_crop_min_m=lower.tolist(),map_crop_max_m=upper.tolist()))
        for variant,v in tables_by_variant.items():
            np.savetxt(data/(slug+'_'+variant+'_errors.csv'),v,delimiter=',',header='relative_s,position_error_m,orientation_error_deg,dx,dy,dz,valid',comments='')
    auditfolder=ROOT/'outputs/paper_suite_analysis_v1'
    for quantity,column,name,ylim in [('speed',None,'diagnostic_smoke18_speed',(0,40)),
                                       ('position',None,'diagnostic_smoke18_position',(0,1700))]:
        fig,ax=canvas();spans=shade(ax,'Smoke18')
        for index,folder in enumerate(['smoke18_off_state_audit_v3','smoke18_skip57_diagnostic']):
            v=np.loadtxt(auditfolder/folder/'states.csv',delimiter=',',skiprows=1)
            if quantity=='speed':y=np.linalg.norm(v[:,4:7],axis=1)
            else:
                run=next(r for r in results if r['name']=='Smoke18' and r['variant']=='doppler_off')
                settings=json.loads((Path(run['run'])/'settings.json').read_text());ref=np.loadtxt(settings['reference'],delimiter=',',skiprows=1)
                truth=np.column_stack([np.interp(v[:,0]+settings['reference_origin_s'],ref[:,0],ref[:,j]) for j in [1,2,3]])
                y=np.linalg.norm(v[:,1:4]-truth,axis=1)
            ax.plot(v[:,0],y,c=OFF if index==0 else '#009E73',lw=1.6)
        ax.axvline(mechanism['update_relative_s'],color=REF,ls='--',lw=1)
        ax.set_xlim(0,130);ax.set_ylim(*ylim)
        save(fig,ax,name,'Diagnostic ONLY: orange original OFF, green omit one +57.1s update; black vertical update time; '+quantity,spans)
    (args.output/'figure_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    provenance=dict(batch=str(args.batch.resolve()),artifacts='9 frozen official runs; supplementary diagnostic branch is separated',
        source_sha256={str(p):digest(p) for p in [args.batch/'results.json',args.batch/'summary.json',args.batch/'protocol.json',Path(__file__)]},
        no_image_text=True,figure_count=len(manifest['figures']),tables=[p.name for p in sorted(tables.glob('*.csv'))])
    (args.output/'provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
    print(json.dumps(provenance,indent=2))


if __name__=='__main__':main()
