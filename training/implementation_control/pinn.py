"""S11 PINN timing, fitted readout and retrospective checkpoint scoring."""
import gc
import hashlib
import json
import math
import time
import numpy as np
import torch
from readout import phase, postfit, prediction
from glutamate_capacity_models import SizedTanh
from glutamate_cwp_notebook import residual
from glutamate_synthetic_graphs import PlainGraph
import full_step as m

def model_for(seed=0):
    model = SizedTanh(seed, 128, 3).cuda()
    assert sum(p.numel() for p in model.parameters()) == 33665
    return model


def batch_losses(model,b,step):
    pixels, frames, _, _, q = b.paired(step)
    obs = torch.cat([b.coords[pixels], b.times[frames,None]],1)
    targets = b.values[frames,pixels]
    return ((model(obs).reshape(-1)-targets).square().mean(),
            residual(model,q,{"diffusion":b.diffusion}).square().mean())


class TraditionalFull(m.FullStep):
    def update(self):
        self.lr.copy_((.01*(1+torch.cos(self.step.float()*math.pi/self.schedule_steps))).squeeze())
        self.optimizer.zero_grad(set_to_none=True)
        self.data_loss, self.pde_loss = batch_losses(self.model,self.batches,self.step)
        self.loss = self.data_loss+1e-4*self.pde_loss
        self.loss.backward()
        self.norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(),1.,foreach=True)
        self.optimizer.step()
        self.step.add_(1)
        return self.loss


def init_split(model,batches):
    return PlainGraph(model,batches.coords,batches.times,batches.values,batches.diffusion,
                      ndata=batches.ndata,npde=batches.npde)


def split_step(runner, b, sid, opt, sched):
    pixels, frames, _, _, q = b.paired(sid)
    runner.set_data(pixels,(frames.float()+.25)/len(b.times),1e-4)
    runner.set_pde(q)
    runner.replay()
    norm=torch.nn.utils.clip_grad_norm_(runner.model.parameters(),1.)
    opt.step()
    sched.step()
    return norm


def apply_readout(model,b,data,folder):
    held=np.load(folder/"held.npz")
    times=torch.as_tensor(np.r_[data["times"],held["times"]],device="cuda")
    all_values=prediction(model,"traditional",b.coords,times).astype(float)
    obs=data["values"].astype(float)
    gain,offset=postfit(all_values[:len(obs)],obs,"pixel_affine")
    scale=float(data["normalization_scale"])
    pred=(all_values[len(obs):]*gain+offset)*scale
    return pred,gain,offset,held["values"].astype(float)*scale


def metrics(p,y):
    return dict(relative_L2_percent=float(100*np.linalg.norm(p-y)/np.linalg.norm(y)),
                RMSE=float(np.sqrt(np.mean((p-y)**2))),correlation=float(np.corrcoef(p.ravel(),y.ravel())[0,1]))


def warmup(data):
    b=m.Batches(data,16,0)
    for backend in ("legacy","new"):
        model=model_for()
        if backend=="legacy":
            run=init_split(model,b)
            opt=torch.optim.Adam(model.parameters(),lr=.02)
            sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,8000)
            for i in range(12):
                split_step(run,b,torch.tensor([i],device="cuda"),opt,sched)
        else:
            run=TraditionalFull(model,b,"traditional")
            run.capture()
            for _ in range(8):
                run.graph.replay()
        torch.cuda.synchronize()
        del run.graph,run,model


def case(folder,root,steps):
    backend,repeat="new","warm"
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    warmup(np.load(folder/"train.npz"))
    gc.collect()
    torch.cuda.empty_cache()
    out=root/"traditional"/backend/repeat
    out.mkdir(parents=True,exist_ok=True)
    phases={}
    sync=torch.cuda.synchronize
    tic=time.perf_counter()
    with phase(phases,"data_setup_including_sampling",sync):
        data=np.load(folder/"train.npz")
        meta=json.loads((folder/"dataset.json").read_text())
        b=m.Batches(data,steps,0)
        model=model_for()
        run=TraditionalFull(model,b,"traditional")
    train_start=time.perf_counter()
    snaps=[]
    with phase(phases,"capture_including_warmup",sync):
        run.capture()
    with phase(phases,"remaining_updates",sync):
        for i in range(4,steps):
            run.graph.replay()
            norm=run.norm
            if (i+1)%250==0:
                sync()
                if not torch.isfinite(run.loss).item() or not torch.isfinite(norm).item():
                    raise RuntimeError("nonfinite state")
                state={k:v.detach().cpu() for k,v in model.state_dict().items()}
                snaps.append((i+1,time.perf_counter()-train_start,state))
    assert run.step.item()==steps
    with phase(phases,"save_final_checkpoint",sync):
        torch.save({k:v.detach().cpu() for k,v in model.state_dict().items()},out/"final.pt")
    with phase(phases,"predict_calibrate_score",sync):
        pred,gain,offset,truth=apply_readout(model,b,data,folder)
        gap=np.asarray(meta["gap_held_mask"],dtype=bool)
        scores=dict(whole_held=metrics(pred,truth),gap=metrics(pred[gap],truth[gap]))
    with phase(phases,"save_compressed_predictions",sync):
        np.savez_compressed(out/"predictions.npz",held_prediction=pred.astype("f4"),gain=gain,offset=offset)
    wall=time.perf_counter()-tic
    curve=[]
    held=np.load(folder/"held.npz")
    t=torch.as_tensor(np.r_[data["times"],held["times"]],device="cuda")
    obs=data["values"].astype(float)
    ref=held["values"].astype(float)
    norm_y=np.linalg.norm(ref)
    scale=float(data["normalization_scale"])
    for step,train_s,state in snaps:
        model.load_state_dict(state)
        sync()
        start=time.perf_counter()
        vals=prediction(model,"traditional",b.coords,t)
        p0,ph=vals[:len(obs)].astype(float),vals[len(obs):].astype(float)
        g,bias=postfit(p0,obs,"pixel_affine")
        yh=(ph*g+bias)*scale
        readout_s=time.perf_counter()-start
        curve.append(dict(step=step,train_s=train_s,prediction_calibration_seconds=readout_s,
                          setup_train_and_readout_seconds=phases["data_setup_including_sampling"]+train_s+readout_s,
                          train_and_readout_seconds=train_s+readout_s,
                          whole_held_relative_L2_percent=float(100*np.linalg.norm(yh/scale-ref)/norm_y)))
    np.testing.assert_allclose(curve[-1]["whole_held_relative_L2_percent"],
                               scores["whole_held"]["relative_L2_percent"],atol=1e-5)
    m.write(out/"accuracy_time.json",curve)
    h=hashlib.sha256()
    for a in b.stream:
        h.update(memoryview(a.cpu().numpy()).cast("B"))
    m.write(out/"timing.json",dict(method="traditional",backend=backend,repeat=repeat,
            steps=steps,seed=0,neural_parameters=33665,stream_sha256=h.hexdigest(),
            stages_seconds=phases,training_capture_and_updates_seconds=phases["capture_including_warmup"]+phases["remaining_updates"],
            metrics=scores,pipeline_seconds=wall,torch_version=torch.__version__,device=torch.cuda.get_device_name(),
            targets={str(k):next((x for x in curve if x["whole_held_relative_L2_percent"]<=k),None) for k in (6,7,8,10)}))
    print(backend,repeat,wall,scores,flush=True)
