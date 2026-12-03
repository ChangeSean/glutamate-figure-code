"""Frozen data splits for the authorised physical-recovery experiment."""
import os,json,time,hashlib
from pathlib import Path
import numpy as np

ROOT=Path('D:/planD/results/glutamate_submission_validation_20261102/activation_ablation')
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
    raise RuntimeError("Use run_glutamate_unified_schedule.py and the frozen original datasets")
