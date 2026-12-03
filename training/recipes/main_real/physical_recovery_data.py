"""Frozen data splits for the authorised physical-recovery experiment."""
import os,json,time,hashlib
from pathlib import Path
import numpy as np

ROOT=Path('D:/planD/results/glutamate_physical_recovery_20261101')
ARTICLE=Path('D:/planD/manuscripts/Product_compleX_Glutamate_PhysicalRecovery_20261101')
METHODS=['product','traditional','ropinn','copinn','spinn','cwp']
COUNTS={'product':4097,'traditional':33665,'ropinn':33665,'copinn':51072,'spinn':51072,'cwp':33665}
GAPS={'gap10_mid':[.45,.55],'gap20_mid':[.4,.6],'gap30_mid':[.35,.65],'gap20_early':[.15,.35],'gap20_late':[.65,.85]}
SIM_SOURCE=Path('D:/planD/results/glutamate_simulation_graph256_20261031/prepared')
AE_SOURCE=Path('D:/planD/results/glutamate_AE2_pure_six_postfit_20261030/prepared/local_AE_2')
H_SOURCE=Path('D:/planD/results/glutamate_H3_no_photometry_20261029/prepared/stable16/local_H_3')
RAW={'local_AE_2':Path('D:/planD/results/glutamate_more_stable_movies_20261029/raw_samples/local_AE_2'),
     'local_H_3':Path('D:/planD/results/glutamate_new_movie_motion_screen_20261029/raw_samples/local_H_3')}

def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,obj):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    for attempt in range(20):
        try:tmp.replace(p);return
        except PermissionError:
            if attempt==19:raise
            time.sleep(.05*(attempt+1))
def freeze(p,obj):
    if Path(p).exists():assert read(p)==obj,f'Frozen record changed: {p}'
    else:write(p,obj)
def gaussian(coords,times,L=1200.):
    xy=(coords.astype(float)-.5)*L;r2=(xy**2).sum(1);w=3600+232*np.asarray(times,float)*200
    return (3600/w[:,None]*np.exp(-r2[None]/(2*w[:,None]))).astype('float32')
def observation_indices(tau,condition):
    available=np.arange(len(tau))
    if condition in GAPS:
        a,b=GAPS[condition];available=available[~((tau>=a-1e-10)&(tau<=b+1e-10))]
    selected=available[np.rint(np.linspace(0,len(available)-1,12)).astype(int)]
    assert len(set(selected))==12 and selected[0]==0 and selected[-1]==len(tau)-1
    return selected
def task_id(kind,movie,condition,method,seed):return f'{kind}/{movie}/{condition}/{method}/seed{seed}'
def dataset_path(task):
    suffix=f'seed{task["seed"]}' if task['condition'].startswith('noise') else 'shared'
    return ROOT/'prepared'/task['kind']/task['movie']/task['condition']/suffix

def prepare():
    ROOT.mkdir(parents=True,exist_ok=True)
    protocol={'version':1,'D_um2_s':116.,'methods':COUNTS,'architecture':{'product_units':256,'tanh_width':128,'tanh_hidden_layers':3,'axis_width':64,'axis_rank':64,'axis_layers':4},
        'simulation':{'seeds':list(range(5)),'LR':.003,'PDE_weight':.01,'pretrain':500,'joint_steps':8000,'ramp':2000,'steps':8500,'normalization':'fixed analytic unit amplitude,scale1; no clean/held fitted scaling'},
        'real':{'seeds':list(range(3)),'movies':['local_AE_2','local_H_3'],'LR':.02,'PDE_weight':1e-4,'pretrain':0,'ramp':0,'steps':8000,'source_window':[20,100],'extra_baseline_frame':0},
        'gap_intervals_closed':GAPS,'gap_sampling':'12 uniform available-frame indices outside the closed gap,including both ends',
        'noise_SNR_dB':[30,20,10],'noise_sigma':'RMS(clean allowed observed values)/10**(SNR/20); design-only,not an input to model',
        'noise_rng':'91000+seed observed;92000+seed held;common standardized noise across SNRs/methods',
        'physical_derivative_points':16384,'physical_derivative_design':'same deterministic Sobol spatial points, stratified over public held times;no derivative targets enter fitting',
        'postfit':{'gain_ridge':.001,'offset_ridge':.01,'gain_bounds':[.25,4.],'fit':'real observed frames only; simulation identity'},
        'regional_annuli_um':[[0,100],[100,200],[200,300]],'source_exclusion_pixels':6,
        'all_methods_CUDA_graph':True,'Product_joint_execution':'fused exact parameter backward','simulation_pretrain_execution':'native data-only graph',
        'data_batch':4096,'PDE_batch':2048,'optimizer':'Adam+cosine+clipnorm1','no_tuning':True,'final_checkpoint_only':True,
        'snapshots_every':{'simulation':500,'real':250},'error_targets_percent':{'simulation':[.5,1.,2.],'real':[6.,7.,8.,10.]},
        'evaluation':'whole-space/time vector RelativeL2,allheld/gap/commonheld;perseed before averaging',
        'main_tasks':486,'planned_new_fits':480,'planned_reuse':6,'failures_retained':True,'old_results_and_manuscripts_unchanged':True,
        'source_QC':'existing full-source quality manifests;not an observation-only QC claim;no motion warp',
        'noise_claim':'synthetic noise floor is known;no measured real noise ceiling is asserted'}
    freeze(ROOT/'protocol.json',protocol)
    sources={};tasks=[]
    for kind,movies in [('simulation',['diffusion_gaussian']),('real',['local_AE_2','local_H_3'])]:
        conditions=['clean']+([f'noise{n}' for n in [30,20,10]] if kind=='simulation' else [])+list(GAPS)
        for movie in movies:
            basefolder=SIM_SOURCE if kind=='simulation' else AE_SOURCE if movie=='local_AE_2' else H_SOURCE
            base=np.load(basefolder/'train.npz');pack={k:base[k] for k in base.files if k not in ['values','times','frames','normalization_scale']}
            if kind=='simulation':
                frames=np.arange(101);tau=frames/100.;seconds=tau*200;clean=gaussian(base['coords'],tau);annotation={}
            else:
                inspection=read(RAW[movie]/'inspection.json');frames=np.arange(20,101);seconds=np.asarray(inspection['timestamps'])[frames];tau=(seconds-seconds[0])/(seconds[-1]-seconds[0])
                crop=[52,70] if movie=='local_AE_2' else [18,60];wound=[116,134] if movie=='local_AE_2' else [82,124];annotation={'crop_xy':crop,'wound_xy':wound}
                x,y=crop;images=[]
                for f in frames:
                    path=RAW[movie]/f'frame_{f:04d}_c0.npy';images.append(np.load(path)[y:y+128,x:x+128].astype(float));sources[str(path)]=sha(path)
                clean=((np.asarray(images)-base['baseline'])/base['denominator'])[:,base['mask']]
                np.testing.assert_allclose(clean[np.searchsorted(frames,base['frames'])],base['values']*float(base['normalization_scale']),rtol=2e-6,atol=2e-6)
                sources[str(RAW[movie]/'inspection.json')]=sha(RAW[movie]/'inspection.json')
            sources[str(basefolder/'train.npz')]=sha(basefolder/'train.npz')
            observed_sets={c:observation_indices(tau,c) for c in conditions};common=np.setdiff1d(np.arange(len(frames)),np.unique(np.concatenate(list(observed_sets.values()))))
            for condition in conditions:
                obs=observed_sets[condition];held=np.setdiff1d(np.arange(len(frames)),obs);gap=GAPS.get(condition)
                gap_mask=np.zeros(len(held),bool) if gap is None else (tau[held]>=gap[0]-1e-10)&(tau[held]<=gap[1]+1e-10)
                for noise_seed in (range(5) if condition.startswith('noise') else [0]):
                    task={'kind':kind,'movie':movie,'condition':condition,'seed':noise_seed};folder=dataset_path(task);folder.mkdir(parents=True,exist_ok=True)
                    if not (folder/'dataset.json').exists():
                        observed=clean[obs].copy();noisy_held=None;sigma=0.
                        if condition.startswith('noise'):
                            snr=int(condition[5:]);sigma=float(np.sqrt(np.mean(observed.astype(float)**2))/10**(snr/20))
                            observed=observed+sigma*np.random.default_rng(91000+noise_seed).standard_normal(observed.shape)
                            noisy_held=clean[held]+sigma*np.random.default_rng(92000+noise_seed).standard_normal(clean[held].shape)
                        scale=1. if kind=='simulation' else max(float(np.percentile(abs(observed),99)),1e-6)
                        # Preserve the exact existing clean AE2 file so reuse is byte verified.
                        if kind=='real' and movie=='local_AE_2' and condition=='clean':
                            (folder/'train.npz').write_bytes((AE_SOURCE/'train.npz').read_bytes());scale=float(base['normalization_scale'])
                            (folder/'held.npz').write_bytes((AE_SOURCE/'held.npz').read_bytes());held_data=dict(np.load(folder/'held.npz'))
                            np.testing.assert_array_equal(frames[obs],base['frames'])
                        else:
                            np.savez_compressed(folder/'train.npz',**pack,values=(observed/scale).astype('float32'),times=tau[obs].astype('float32'),frames=frames[obs],normalization_scale=scale)
                            held_data={'values':(clean[held]/scale).astype('float32'),'times':tau[held].astype('float32'),'frames':frames[held]}
                            if noisy_held is not None:held_data['noisy_values']=(noisy_held/scale).astype('float32')
                            np.savez_compressed(folder/'held.npz',**held_data)
                        meta={'kind':kind,'movie':movie,'condition':condition,'gap':gap,'observation_count':12,'observation_frames':frames[obs].tolist(),'held_frames':frames[held].tolist(),
                            'held_times_normalized':tau[held].tolist(),'observation_times_s':seconds[obs].tolist(),'held_times_s':seconds[held].tolist(),
                            'gap_held_mask':gap_mask.tolist(),'common_held_mask':np.isin(held,common).tolist(),'normalization_scale':scale,'noise_sigma':sigma,
                            'time_span_s':float(base['time_span_s']),'length_um':float(base['length_um']),'annotation':annotation,
                            'train_sha256':sha(folder/'train.npz'),'held_sha256':sha(folder/'held.npz'),'baseline_extra_frame':0 if kind=='real' else None,
                            'boundary_information':'observed frames only,no separate analytic IC/BC loss','no_held_in_scale_or_initialization':True}
                        freeze(folder/'dataset.json',meta)
                for method in METHODS:
                    for seed in range(5 if kind=='simulation' else 3):
                        t={'kind':kind,'movie':movie,'condition':condition,'method':method,'seed':seed};t['id']=task_id(**t);t['dataset']=str(dataset_path(t));tasks.append(t)
    assert len(tasks)==486
    freeze(ROOT/'source_data_hashes.json',sources);freeze(ROOT/'tasks.json',tasks)
    return tasks
