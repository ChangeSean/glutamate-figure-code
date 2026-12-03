"""SPINN modified-MLP adaptation of pinned stnamjef/SPINN official code.

Three one-coordinate branches, U/V gates, rank-product sum, actual forward AD.
No cognitive loss; width/rank equal the existing compact CoPINN backbone.
"""
import numpy as np
import torch
from torch.func import jvp


class ModifiedAxis(torch.nn.Module):
    def __init__(self,width=24,rank=32,layers=4):
        super().__init__()
        self.U=torch.nn.Linear(1,width);self.V=torch.nn.Linear(1,width);self.H=torch.nn.Linear(1,width)
        self.gates=torch.nn.ModuleList([torch.nn.Linear(width,width) for _ in range(layers-1)])
        self.output=torch.nn.Linear(width,rank)
        for layer in [self.U,self.V,self.H,*self.gates,self.output]:
            torch.nn.init.xavier_normal_(layer.weight);torch.nn.init.zeros_(layer.bias)

    def forward(self,q):
        u=torch.tanh(self.U(q));v=torch.tanh(self.V(q));h=torch.tanh(self.H(q))
        for layer in self.gates:
            z=torch.tanh(layer(h));h=(1-z)*u+z*v
        return self.output(h)


class SPINNField(torch.nn.Module):
    def __init__(self,seed=0,width=24,rank=32,layers=4,space_scale=4.,center_space=True):
        super().__init__();torch.manual_seed(seed)
        self.axes=torch.nn.ModuleList([ModifiedAxis(width,rank,layers) for _ in range(3)])
        self.space_scale=float(space_scale);self.center_space=bool(center_space)

    def feature(self,q,axis):
        return (q-(.5 if self.center_space else 0.))*self.space_scale if axis<2 else q

    def packed_layers(self):
        # Batch three independent axis MLPs without sharing their parameters.
        layers=[[net.U,net.V,net.H,*net.gates,net.output] for net in self.axes]
        return [(torch.stack([ls[k].weight for ls in layers]),torch.stack([ls[k].bias for ls in layers])[:,None,:]) for k in range(len(layers[0]))]

    def apply_axes(self,raw,packed):
        q=torch.stack([self.feature(raw[i],i) for i in range(3)])
        def linear(a,layer):return torch.bmm(a,layer[0].transpose(1,2))+layer[1]
        u=torch.tanh(linear(q,packed[0]));v=torch.tanh(linear(q,packed[1]));h=torch.tanh(linear(q,packed[2]))
        for layer in packed[3:-1]:
            z=torch.tanh(linear(h,layer));h=(1-z)*u+z*v
        return linear(h,packed[-1])

    def factor_inputs(self,q):
        axes=[];inverses=[]
        for i in range(3):
            a,inv=torch.unique(q[:,i].detach(),sorted=True,return_inverse=True);axes.append(a[:,None]);inverses.append(inv)
        n=max(len(a) for a in axes)
        # Padding has no effect: only original factor rows are gathered below.
        padded=torch.stack([torch.cat([a,a[:1].expand(n-len(a),1)]) for a in axes])
        return padded,inverses

    def forward(self,q):
        packed=self.packed_layers()
        if q.requires_grad:
            factors=self.apply_axes(q.T[:,:,None],packed)
        else:
            raw,inverses=self.factor_inputs(q);values=self.apply_axes(raw,packed)
            factors=[values[i][inverses[i]] for i in range(3)]
        return (factors[0]*factors[1]*factors[2]).sum(1,keepdim=True)


def spinn_residual(model,q,coef):
    """Factorized coordinate propagation with nested forward-mode JVPs."""
    raw,inverses=model.factor_inputs(q);packed=model.packed_layers()
    f=lambda a:model.apply_axes(a,packed)
    value_and_first=lambda a:jvp(f,(a,),(torch.ones_like(a),))
    (value,first),(_,second)=jvp(value_and_first,(raw,),(torch.ones_like(raw),))
    x,y,t=[[a[i][inverses[i]] for a in [value,first,second]] for i in range(3)]
    r=(x[0]*y[0]*t[1]-coef['diffusion']*(x[2]*y[0]+x[0]*y[2])*t[0]).sum(1,keepdim=True)
    return r


def factorized_collocation(coords,valid_lookup,batch=2048,axis_count=16):
    """Masked Cartesian proposals then uniform selection to the shared budget.

    The candidate grid has16 x16 spatial axis coordinates x16 random times.
    Filter with the SAME interior/source mask as other methods; exactly2048
    valid residual points remain after subsampling. Networks see only axes.
    """
    device=coords.device;side=valid_lookup.shape[0]
    xx=torch.randperm(side,device=device)[:axis_count]
    yy=torch.randperm(side,device=device)[:axis_count]
    times=torch.rand(axis_count,device=device)
    mx,my=torch.meshgrid(xx,yy,indexing='ij');ids=valid_lookup[my.flatten(),mx.flatten()]
    ids=ids[ids>=0]
    if len(ids)==0:raise RuntimeError('No valid masked Cartesian proposals')
    spatial=ids.repeat_interleave(axis_count);temporal=times.repeat(len(ids))
    # Uniform sampling without replacement whenever the candidate set permits.
    sel=(torch.randperm(len(spatial),device=device)[:batch] if len(spatial)>=batch else torch.randint(len(spatial),(batch,),device=device))
    selected=spatial[sel]
    return torch.cat([coords[selected],temporal[sel,None]],1),{'residual_points':batch,'unique_x':len(torch.unique(coords[selected,0])),'unique_y':len(torch.unique(coords[selected,1])),'unique_t':len(torch.unique(temporal[sel])),'candidate_points':len(spatial)}


def checks():
    torch.set_num_threads(4);m=SPINNField(47).double()
    assert sum(p.numel() for p in m.parameters())==8232
    # Compare the parameter-identical compact CoPINN forward backbone.
    from glutamate_copinn import CoPINNField
    co=CoPINNField(47).double();co.load_state_dict(m.state_dict())
    q=torch.tensor(np.random.default_rng(47).random((23,3)),dtype=torch.double,requires_grad=True)
    torch.testing.assert_close(m(q),co(q),rtol=1e-12,atol=1e-14)
    coef={'diffusion':116*200/1200**2}
    u=m(q);g=torch.autograd.grad(u.sum(),q,create_graph=True)[0]
    xx=torch.autograd.grad(g[:,0].sum(),q,create_graph=True)[0][:,0:1]
    yy=torch.autograd.grad(g[:,1].sum(),q,create_graph=True)[0][:,1:2]
    reference=g[:,2:3]-coef['diffusion']*(xx+yy)
    r=spinn_residual(m,q,coef);torch.testing.assert_close(r,reference,rtol=1e-8,atol=1e-10)
    params=list(m.parameters())
    a=torch.autograd.grad(r.square().mean(),params,allow_unused=True)
    b=torch.autograd.grad(reference.square().mean(),params,allow_unused=True)
    maxg=0.
    for p,ga,gb in zip(params,a,b):
        ga=torch.zeros_like(p) if ga is None else ga;gb=torch.zeros_like(p) if gb is None else gb
        torch.testing.assert_close(ga,gb,rtol=1e-7,atol=1e-9);maxg=max(maxg,float((ga-gb).abs().max()))
    # Explicit CP contraction on a Cartesian grid equals gathered paired values.
    axes=[torch.tensor(v,dtype=torch.double)[:,None] for v in [[.1,.4],[.2,.7,.8],[.3,.6]]]
    factors=[net(m.feature(v,i)) for i,(net,v) in enumerate(zip(m.axes,axes))]
    grid=torch.einsum('ir,jr,kr->ijk',*factors)
    mesh=torch.meshgrid(*[a[:,0] for a in axes],indexing='ij');qg=torch.stack(mesh,-1).reshape(-1,3)
    torch.testing.assert_close(grid.flatten(),m(qg)[:,0],rtol=1e-10,atol=1e-12)
    return {'passed':True,'neural_parameters':8232,'residual_max_error':float((r-reference).abs().max().detach()),'parameter_gradient_max_error':maxg,'CP_contraction_checked':True,'same_forward_backbone_as_CoPINN':True,'actual_torch_func_forward_AD':True,'cognitive_weighting':False}

if __name__=='__main__':
    import json
    print(json.dumps(checks(),indent=2))
