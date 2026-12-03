"""One isolated, resumable fit; no held targets are opened in training."""
import time,json,hashlib
from pathlib import Path
from collections import deque
import numpy as np,torch
from physical_recovery_data import ROOT,COUNTS,read,write,sha
from glutamate_lightweight_product import LightweightProduct
from glutamate_capacity_models import SizedTanh
from glutamate_copinn import CoPINNField
from glutamate_spinn import SPINNField,factorized_collocation
from glutamate_cwp_notebook import valid_points,neighbours,recenter
from glutamate_synthetic_graphs import PlainGraph,ProductGraph
from glutamate_synthetic_axis_graphs import CoGraph,SPGraph,CWPGraph
from product_cauchy_fused import FusedProductGraph
from glutamate_product_axis_evaluation import FixedAxes,full_observed_predictions
from glutamate_init_activation_model import tensor_sha
import product_cauchy_cuda_runtime as runtime

def model_for(method,seed,d,initialise=True):
    if method=='product':
        m=LightweightProduct(256,seed)
        if initialise:m.initialize_observed_centres(*[torch.from_numpy(d[k]) for k in ['coords','times','values']],seed)
    elif method in ['copinn','spinn']:m=(CoPINNField if method=='copinn' else SPINNField)(seed,width=64,rank=64,layers=4)
    else:m=SizedTanh(seed,128,3)
    assert sum(p.numel() for p in m.parameters())==COUNTS[method]
    return m

def prediction(model,method,coords,times):
    with torch.no_grad():
        axes=FixedAxes(coords,times)
        if method=='product':return full_observed_predictions(model,axes).cpu().numpy()
        if method in ['copinn','spinn']:
            x=model.axes[0](model.feature(axes.x[:,None],0));y=model.axes[1](model.feature(axes.y[:,None],1));t=model.axes[2](times[:,None]);return (t@(x[axes.x_index]*y[axes.y_index]).T).cpu().numpy()
        n=len(coords);result=[]
        for t in times:
            parts=[]
            for lo in range(0,n,65536):
                xy=coords[lo:lo+65536];parts.append(model(torch.cat([xy,torch.full((len(xy),1),float(t),device=coords.device)],1)).reshape(-1).cpu().numpy())
            result.append(np.concatenate(parts))
        return np.asarray(result)

def reuse(task,out,key):
    if task['kind']!='real' or task['movie']!='local_AE_2' or task['condition']!='clean' or task['method'] not in ['product','traditional']:return None
    if task['method']=='product':source=Path('D:/planD/results/glutamate_product_fusion_20261031/training/runs/product256_fused')/f'seed{task["seed"]}'
    else:source=Path('D:/planD/results/glutamate_AE2_graph_time_to_accuracy_20261031/runs/traditional128_shared')/f'seed{task["seed"]}'
    r=read(source/'run.json');assert r['status']=='completed' and r['step']==8000 and r['neural_parameters']==COUNTS[task['method']] and r['photometric_parameters']==0
    assert sha(source/'final.pt')==r['checkpoint_sha256']
    srcdata=Path('D:/planD/results/glutamate_AE2_graph_time_to_accuracy_20261031/prepared');dpath=Path(task['dataset'])
    assert sha(dpath/'train.npz')==sha(srcdata/'train.npz') and sha(dpath/'held.npz')==sha(srcdata/'held.npz')
    d=np.load(dpath/'train.npz');model=model_for(task['method'],task['seed'],d);old=torch.load(source/'step00000.pt',map_location='cpu',weights_only=False)['model']
    assert all(torch.equal(v,old[k]) for k,v in model.state_dict().items())
    # Verify the entire scheduled stream at all original audit points.
    c=torch.as_tensor(d['coords'],device='cuda');valid=torch.as_tensor(d['collocation_ids'],device='cuda').long();common=torch.Generator(device='cuda').manual_seed(31000+task['seed']);aux=torch.Generator(device='cuda').manual_seed(831000+task['seed']);trace={}
    for s in range(8000):
        pi=torch.randint(len(c),(4096,),device='cuda',generator=common);u=torch.rand(4096,device='cuda',generator=common);gen=aux if s<500 else common
        ids=valid[torch.randint(len(valid),(2048,),device='cuda',generator=gen)];tq=torch.rand(2048,1,device='cuda',generator=gen)
        if s in [0,499,1999,7999]:trace[f'0:{s+1}']={'pixel_ids':tensor_sha(pi),'time_quantiles':tensor_sha(u),'pde_ids':tensor_sha(ids),'pde_times':tensor_sha(tq)}
    assert trace==read(source/'sampling_audit.json'),'Reuse sampling mismatch'
    write(out/'reuse_audit.json',{'passed':True,'source':str(source),'same_initialization':True,'same_sampling':True,'same_byte_identical_data':True,'source_checkpoint_sha256':sha(source/'final.pt')})
    r={**task,'status':'trained','reused':True,'source_directory':str(source),'run_directory':str(out),'fingerprint':key,'step':8000,'training_s':r['training_s'],'capture_s':r['capture_s'],'neural_parameters':COUNTS[task['method']],'held_labels_opened_in_fit':False,'checkpoint_sha256':sha(source/'final.pt'),'attempts':[]}
    write(out/'run.json',r);return r

def fit(task,smoke=False):
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;runtime.CACHE=ROOT/'kernel_cache'
    out=ROOT/('smoke' if smoke else 'runs')/task['id'];out.mkdir(parents=True,exist_ok=True)
    meta=read(Path(task['dataset'])/'dataset.json');key=hashlib.sha256(json.dumps({'task':task,'protocol':read(ROOT/'protocol.json'),'sources':read(ROOT/'source_hashes.json'),'train':meta['train_sha256'],'smoke':smoke},sort_keys=True).encode()).hexdigest()
    old=read(out/'run.json') if (out/'run.json').exists() else {}
    if old:
        assert old['fingerprint']==key
        if old['status'] in ['trained','completed']:return old
    if not smoke and not old:
        reused=reuse(task,out,key)
        if reused:return reused
    record={**old,**task,'fingerprint':key,'status':'running','run_directory':str(out),'held_labels_opened_in_fit':False,'attempts':old.get('attempts',[])+[{'started_unix':time.time()}]};write(out/'run.json',record)
    try:
        folder=Path(task['dataset']);assert sha(folder/'train.npz')==meta['train_sha256'];d=np.load(folder/'train.npz');method=task['method'];seed=task['seed'];sim=task['kind']=='simulation'
        m=model_for(method,seed,d);write(out/'initialization.json',{'state_hashes':{k:tensor_sha(v) for k,v in m.state_dict().items()},'observed_only':True,'parameters':COUNTS[method]});m=m.cuda()
        coords,times,values=[torch.as_tensor(d[k],device='cuda') for k in ['coords','times','values']];valid=torch.as_tensor(d['collocation_ids'],device='cuda').long();axes=FixedAxes(coords,times)
        side=d['mask'].shape[0];lookup=torch.full((side,side),-1,device='cuda',dtype=torch.long);xy=(coords[valid]*(side-1)).round().long();lookup[xy[:,1],xy[:,0]]=valid
        diffusion=116*float(d['time_span_s'])/float(d['length_um'])**2;total=8000;pretrain=0;ramp=1;terminal=1e-4;lr=.02
        if smoke:total=4;pretrain=0;ramp=1
        opt=torch.optim.Adam(m.parameters(),lr=lr);scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,8000)
        common=torch.Generator(device='cuda').manual_seed(31000+seed);aux=torch.Generator(device='cuda').manual_seed(831000+seed);torch.manual_seed(61000+seed)
        recent=deque(maxlen=10);variance=1.;anchors=dual=None;start=0;elapsed=0.;capture_s=0.;trace={}
        resume=out/'resume.pt'
        if resume.exists():
            z=torch.load(resume,map_location='cuda',weights_only=False);assert z['fingerprint']==key;m.load_state_dict(z['model']);opt.load_state_dict(z['optimizer']);scheduler.load_state_dict(z['scheduler']);start=z['step'];elapsed=z['elapsed_s'];capture_s=z['capture_s'];trace=z['trace']
            common.set_state(z['common_rng'].cpu());aux.set_state(z['aux_rng'].cpu());torch.set_rng_state(z['rng_cpu'].cpu());torch.cuda.set_rng_state(z['rng_cuda'].cpu());recent.extend(z['recent']);variance=z['variance'];anchors=z['anchors'];dual=z['dual']
        else:torch.save({'model':{k:v.detach().cpu() for k,v in m.state_dict().items()},'step':0},out/'step00000.pt')
        runner=None;old_joint=None;torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();tic=time.perf_counter()
        for step in range(start,total):
            joint=step>=pretrain;epoch=step-pretrain+1;weight=terminal*min(1.,epoch/ramp) if joint else 0.
            if runner is None or joint!=old_joint:
                cls=(FusedProductGraph if joint else ProductGraph) if method=='product' else {'traditional':PlainGraph,'ropinn':PlainGraph,'copinn':CoGraph,'spinn':SPGraph,'cwp':CWPGraph}[method]
                build=time.perf_counter();runner=cls(m,coords,times,values,diffusion,joint=joint,**({'axes':axes} if method=='product' else {}));capture_s+=time.perf_counter()-build
                if method=='cwp' and joint and dual is not None:runner.dual.copy_(dual)
                old_joint=joint
            pi=torch.randint(len(coords),(4096,),device='cuda',generator=common);u=torch.rand(4096,device='cuda',generator=common);runner.set_data(pi,u,weight)
            if joint:
                gen=aux if not sim and step<500 else common;ids=valid[torch.randint(len(valid),(2048,),device='cuda',generator=gen)];tq=torch.rand(2048,1,device='cuda',generator=gen);q=torch.cat([coords[ids],tq],1)
                if method=='product':runner.set_indices(ids,tq)
                else:
                    if method=='ropinn':
                        radius=min(.01,1e-4/max(variance,1e-12));delta=torch.rand_like(q)*radius;delta[:,2:]=torch.minimum(delta[:,2:],1-q[:,2:]);candidate=q+delta;q=torch.where(valid_points(candidate,lookup)[:,None],candidate,q)
                    elif method=='spinn':q,_=factorized_collocation(coords,lookup,2048,16)
                    elif method=='cwp':
                        if anchors is None:anchors=q.clone()
                        q=anchors;near=neighbours(anchors,lookup,5,.01);runner.near.copy_(near)
                    runner.set_pde(q,epoch)
            ld,lp,loss=runner.replay()
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss')
            if method=='ropinn' and joint:
                recent.append(torch.cat([p.grad.detach().flatten() for p in m.parameters()]).cpu());stack=torch.stack(list(recent));variance=float((stack.std(0,unbiased=False)/(stack.abs().mean(0)+1e-6)).mean())
                if not np.isfinite(variance) or variance==0:variance=1.
            norm=torch.nn.utils.clip_grad_norm_(m.parameters(),1.)
            if not torch.isfinite(norm):raise RuntimeError('Nonfinite gradient')
            if method=='cwp' and joint:
                dual=runner.dual
                if epoch%200==0:anchors=recenter(runner.neighbor_r,near)
            opt.step();scheduler.step()
            if step in [0,499,1999,total-1]:trace[str(step+1)]={'pixels':tensor_sha(pi),'time_quantiles':tensor_sha(u),**({'pde_ids':tensor_sha(ids),'pde_times':tensor_sha(tq)} if joint else {})}
            if (step+1)%250==0 or step+1==total or (smoke and step+1==pretrain):
                torch.cuda.synchronize();duration=elapsed+time.perf_counter()-tic;log={'step':step+1,'data':float(ld),'pde':float(lp),'method_physics_loss':float(runner.method_pde),'loss':float(loss),'pde_weight':weight,'lr':opt.param_groups[0]['lr'],'elapsed_s':duration}
                with (out/'history.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(log)+'\n')
                torch.save({'model':{k:v.detach().cpu() for k,v in m.state_dict().items()},'step':step+1},out/f'step{step+1:05d}.pt')
                payload={'fingerprint':key,'model':m.state_dict(),'optimizer':opt.state_dict(),'scheduler':scheduler.state_dict(),'step':step+1,'elapsed_s':duration,'capture_s':capture_s,'trace':trace,'common_rng':common.get_state(),'aux_rng':aux.get_state(),'rng_cpu':torch.get_rng_state(),'rng_cuda':torch.cuda.get_rng_state(),'recent':list(recent),'variance':variance,'anchors':anchors,'dual':dual}
                temp=out/'resume.tmp';torch.save(payload,temp);temp.replace(resume);record.update(step=step+1,last_log=log);write(out/'run.json',record)
        duration=elapsed+time.perf_counter()-tic;torch.save({'model':{k:v.detach().cpu() for k,v in m.state_dict().items()},'step':total},out/'final.pt');write(out/'sampling_audit.json',trace)
        record.update(status='trained',step=total,training_s=duration,capture_s=capture_s,neural_parameters=COUNTS[method],photometric_parameters_in_training=0,peak_GPU_MiB=torch.cuda.max_memory_allocated()/1024**2,checkpoint_sha256=sha(out/'final.pt'),reused=False)
        write(out/'run.json',record);return record
    except BaseException as exc:
        record['status']='interrupted' if isinstance(exc,KeyboardInterrupt) else 'failed';record['attempts'][-1]['error']=repr(exc);write(out/'run.json',record);raise
