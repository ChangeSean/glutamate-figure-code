"""Notebook-aligned CWP core, with explicit correction of [N]x[N,1] broadcast.

User reference: Heat PINN CWP-500.ipynb. Core: absolute residual smoothing,
mean-one EMA target, updated detached pointwise weights squared in the loss,
five-neighbour-only relocation. Compact backbone and external budget are shared.
"""
import torch


class CWPField(torch.nn.Module):
    def __init__(self,seed=0):
        super().__init__();torch.manual_seed(seed)
        layers=[];n=3
        for _ in range(3):
            layers.extend([torch.nn.Linear(n,64),torch.nn.Tanh()]);n=64
        output=torch.nn.Linear(n,1);layers.append(output)
        self.net=torch.nn.Sequential(*layers)
        torch.nn.init.xavier_uniform_(output.weight,gain=.01)
        torch.nn.init.zeros_(output.bias)

    def forward(self,q):
        return self.net(torch.cat([(q[:,:2]-.5)*4,q[:,2:3]],1))


def residual(model,q,coef,parameter_graph=True):
    q=q.detach().requires_grad_(True)
    u=model(q);g=torch.autograd.grad(u.sum(),q,create_graph=True)[0]
    xx=torch.autograd.grad(g[:,0].sum(),q,create_graph=parameter_graph,retain_graph=True)[0][:,0:1]
    yy=torch.autograd.grad(g[:,1].sum(),q,create_graph=parameter_graph)[0][:,1:2]
    r=g[:,2:3]-coef['diffusion']*(xx+yy)
    return r if parameter_graph else r.detach()


def valid_points(q,lookup):
    side=lookup.shape[0];xy=(q[:,:2]*(side-1)).round().long()
    inside=((q>=0)&(q<=1)).all(1)
    xy=xy.clamp(0,side-1)
    return inside & (lookup[xy[:,1],xy[:,0]]>=0)


def neighbours(anchors,lookup,count=5,radius=.01):
    """Notebook disk generalized to a 3D ball; clamp box, reject invalid mask."""
    n=len(anchors);result=anchors[:,None,:].expand(n,count,3).clone()
    pending=torch.ones(n,count,device=anchors.device,dtype=torch.bool)
    for _ in range(100):
        k=int(pending.sum())
        if not k:break
        direction=torch.randn(k,3,device=anchors.device,dtype=anchors.dtype)
        direction=direction/direction.norm(dim=1,keepdim=True).clamp_min(1e-20)
        offset=direction*torch.rand(k,1,device=anchors.device,dtype=anchors.dtype).pow(1/3)*radius
        candidate=(anchors[:,None,:].expand(n,count,3)[pending]+offset).clamp(0,1)
        accepted=valid_points(candidate,lookup)
        ids=pending.nonzero();ok=ids[accepted]
        result[ok[:,0],ok[:,1]]=candidate[accepted];pending[ok[:,0],ok[:,1]]=False
    if pending.any():raise RuntimeError('CWP neighbourhood rejection did not converge')
    return result



def update_weights(weights,center_residual,neighbor_residual,eta=.001):
    n=len(weights)
    center_residual=center_residual.reshape(n)
    assert weights.shape==(n,) and neighbor_residual.shape==(n,5)
    smooth=torch.cat([center_residual[:,None],neighbor_residual],1).abs().mean(1)
    target=n*smooth/smooth.sum() if smooth.sum()>0 else torch.ones_like(smooth)
    return ((1-eta)*weights+eta*target).detach()


def weighted_loss(weights,residuals):
    assert weights.ndim==1 and residuals.numel()==weights.numel()
    return (weights*residuals.reshape_as(weights)).square().mean()


def recenter(neighbor_residual,near):
    assert near.shape[:2]==neighbor_residual.shape and near.shape[1]==5
    return near[torch.arange(len(near),device=near.device),neighbor_residual.abs().argmax(1)].detach().clone()


def checks(notebook):
    import ast,json,types
    from pathlib import Path
    torch.set_num_threads(4);torch.manual_seed(123)
    source=''.join(json.loads(Path(notebook).read_text(encoding='utf-8'))['cells'][3]['source'])
    tree=ast.parse(source);cls=next(n for n in tree.body if isinstance(n,ast.ClassDef));methods={n.name:n for n in cls.body if isinstance(n,ast.FunctionDef)}
    # Execute only the inspected pure tensor helper and three weight/loss assignments.
    ns={'torch':torch};module=ast.Module(body=[methods['compute_average_residual'],methods['select_highest_residual_perturbations']],type_ignores=[]);exec(compile(ast.fix_missing_locations(module),'notebook_pure_helpers','exec'),ns)
    assignments=[n for n in methods['loss_func'].body if isinstance(n,ast.Assign) and ast.unparse(n.targets[0]) in ['r_norm','self.rsum','loss_f']]
    assert len(assignments)==3
    code=compile(ast.fix_missing_locations(ast.Module(body=assignments,type_ignores=[])),'notebook_weight_assignments','exec')
    n=23;r=torch.randn(n,1,dtype=torch.double);near_r=torch.randn(n,5,dtype=torch.double);w=torch.rand(n,dtype=torch.double)
    avg=ns['compute_average_residual'](None,r[:,0],near_r)
    context={'torch':torch,'self':types.SimpleNamespace(rsum=w.clone(),gamma=.999),'N_f':n,'avg_residual':avg,'f_pred':r[:,0]}
    exec(code,context)
    actual=update_weights(w,r,near_r)
    torch.testing.assert_close(actual,context['self'].rsum,atol=1e-14,rtol=1e-13)
    loss=weighted_loss(actual,r);torch.testing.assert_close(loss,context['loss_f'],atol=1e-14,rtol=1e-13)
    # Corrected pointwise vector agrees with a slow loop and its parameter gradients.
    rr=r.clone().requires_grad_(True);v=weighted_loss(actual,rr);loop=sum((actual[i]*rr[i,0])**2 for i in range(n))/n
    torch.testing.assert_close(v,loop,atol=1e-14,rtol=1e-13)
    torch.testing.assert_close(torch.autograd.grad(v,rr)[0],torch.autograd.grad(loop,rr)[0],atol=1e-14,rtol=1e-13)
    raw_broadcast=(actual*r).square();assert raw_broadcast.shape==(n,n)
    torch.testing.assert_close(raw_broadcast.mean(),actual.square().mean()*r.square().mean(),atol=1e-14,rtol=1e-13)
    assert abs(float(raw_broadcast.mean()-loss))>1e-8
    # Selection agrees with original notebook, using only five neighbours.
    q=torch.rand(n,5,3,dtype=torch.double);x,t,_=ns['select_highest_residual_perturbations'](None,near_r,q[:,:,0:1],q[:,:,2:3]);picked=recenter(near_r,q)
    torch.testing.assert_close(picked[:,0:1],x);torch.testing.assert_close(picked[:,2:3],t)
    weights=torch.ones(n,dtype=torch.double)/n
    for k in range(2000):weights=update_weights(weights,r,near_r)
    target_mean=1-(1-1/n)*.999**2000
    assert abs(float(weights.mean())-target_mean)<1e-12
    zero=update_weights(torch.ones(n,dtype=torch.double)/n,torch.zeros_like(r),torch.zeros_like(near_r));assert torch.isfinite(zero).all()
    model=CWPField(17).double();assert sum(p.numel() for p in model.parameters())==8641
    q=torch.rand(n,3,dtype=torch.double);coef={'diffusion':.0161111111111};a=residual(model,q,coef);b=residual(model,q,coef,False)
    torch.testing.assert_close(a.detach(),b,atol=1e-12,rtol=1e-11)
    class Exact(torch.nn.Module):
        def forward(self,q):return q[:,0:1]**2+q[:,1:2]**2+4*coef['diffusion']*q[:,2:3]
    exact=residual(Exact(),q,coef,False);assert exact.abs().max()<1e-12
    lookup=torch.arange(65**2).reshape(65,65);anchors=torch.rand(128,3,dtype=torch.double);anchors[:2]=torch.tensor([[0,0,0],[1,1,1]])
    nn=neighbours(anchors,lookup);assert valid_points(nn.reshape(-1,3),lookup).all();assert (nn-anchors[:,None]).norm(dim=2).max()<=.0100000001
    return {'passed':True,'parameters':8641,'notebook_weight_update_max_error':float((actual-context['self'].rsum).abs().max()),'notebook_shape_corrected_loss_difference':float(abs(loss-context['loss_f'])),'broadcast_bug_proven_shape':list(raw_broadcast.shape),'raw_broadcast_loss':float(raw_broadcast.mean()),'correct_pointwise_loss':float(loss),'pointwise_loss_and_gradient_match_loop':True,'resampling_matches_notebook_neighbor_only_argmax':True,'EMA_mean_after_2000':float(weights.mean()),'EMA_mean_expected':target_mean,'zero_residual_guard_passed':True,'analytical_PDE_residual_max':float(exact.abs().max()),'coordinate_AD_max_difference':float((a.detach()-b).abs().max()),'clamp_box_and_mask_check_passed':True}
