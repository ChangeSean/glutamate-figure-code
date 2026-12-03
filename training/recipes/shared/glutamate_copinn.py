"""CoPINN compact PyTorch adaptation of the pinned ICML2025 official JAX code.

Retains modified-MLP U/V/H gates, separable rank sum, differentiable cognitive
weights beta=.001. Axis-loss gradients use scatter sums for sparse paired points;
on a Cartesian batch this exactly equals the official broadcast-axis criterion.
Exact forward derivative propagation replaces nested input AD, not the model.
"""
import math
import numpy as np
import torch


def linear_jet(layer, jets):
    return [torch.nn.functional.linear(v,layer.weight,layer.bias if k==0 else None)
            for k,v in enumerate(jets)]


def tanh_jet(jets):
    v=torch.tanh(jets[0]);s=1-v.square();out=[v]
    if len(jets)>1:out.append(s*jets[1])
    if len(jets)>2:out.append(s*jets[2]-2*v*s*jets[1].square())
    if len(jets)>3:
        out.append(s*jets[3]-6*v*s*jets[1]*jets[2]+(-2+8*v.square()-6*v.pow(4))*jets[1].pow(3))
    return out


def product_jet(a,b):
    return [sum(math.comb(n,k)*a[k]*b[n-k] for k in range(n+1)) for n in range(len(a))]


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

    def jet(self,q,order,scale):
        inp=[q]+[torch.full_like(q,scale)]+[torch.zeros_like(q) for _ in range(max(order-1,0))]
        inp=inp[:order+1]
        u=tanh_jet(linear_jet(self.U,inp));v=tanh_jet(linear_jet(self.V,inp));h=tanh_jet(linear_jet(self.H,inp))
        for layer in self.gates:
            z=tanh_jet(linear_jet(layer,h));vu=[b-a for a,b in zip(u,v)]
            h=[a+b for a,b in zip(u,product_jet(vu,z))]
        return linear_jet(self.output,h)


class CoPINNField(torch.nn.Module):
    def __init__(self,seed=0,width=24,rank=32,layers=4,space_scale=4.,center_space=True):
        super().__init__();torch.manual_seed(seed)
        self.axes=torch.nn.ModuleList([ModifiedAxis(width,rank,layers) for _ in range(3)])
        self.space_scale=float(space_scale);self.center_space=bool(center_space)
        self.width=width;self.rank=rank;self.layers=layers

    def feature(self,q,axis):
        return (q-(.5 if self.center_space else 0.))*self.space_scale if axis<2 else q

    def forward(self,q):
        factors=[]
        for axis,model in enumerate(self.axes):
            if q.requires_grad:
                v=model(self.feature(q[:,axis:axis+1],axis))
            else:
                unique,inverse=torch.unique(q[:,axis],sorted=True,return_inverse=True)
                v=model(self.feature(unique[:,None],axis))[inverse]
            factors.append(v)
        return (factors[0]*factors[1]*factors[2]).sum(1,keepdim=True)

    def axis_jets(self,q,orders):
        jets=[];groups=[]
        for axis,model in enumerate(self.axes):
            unique,inverse=torch.unique(q[:,axis].detach(),sorted=True,return_inverse=True)
            js=model.jet(self.feature(unique[:,None],axis),orders[axis],self.space_scale if axis<2 else 1.)
            jets.append([j[inverse] for j in js]);groups.append((len(unique),inverse))
        return jets,groups


def copinn_residual(model,q,coef,gradient=True):
    jets,groups=model.axis_jets(q,[3,3,2] if gradient else [2,2,1])
    x,y,t=jets;d=coef['diffusion']
    r=(x[0]*y[0]*t[1]-d*(x[2]*y[0]+x[0]*y[2])*t[0]).sum(1)
    if not gradient:return r,None,groups
    rx=(x[1]*y[0]*t[1]-d*(x[3]*y[0]+x[1]*y[2])*t[0]).sum(1)
    ry=(x[0]*y[1]*t[1]-d*(x[2]*y[1]+x[0]*y[3])*t[0]).sum(1)
    rt=(x[0]*y[0]*t[2]-d*(x[2]*y[0]+x[0]*y[2])*t[1]).sum(1)
    return r,torch.stack([rx,ry,rt],1),groups


def cognitive_weights(r,dr,groups,epoch,total_epochs,beta=.001):
    # Official criterion is gradient of mean residual-squared w.r.t. axis inputs.
    # The same axis variable can occur in multiple sparse grid samples.
    per_point=2*r[:,None]*dr/len(r);broadcast=[]
    for axis,(count,inverse) in enumerate(groups):
        marginal=torch.zeros(count,device=r.device,dtype=r.dtype).scatter_add(0,inverse,per_point[:,axis])
        broadcast.append(marginal[inverse])
    difficulty=torch.linalg.vector_norm(torch.stack(broadcast,1),dim=1)
    normalized=(difficulty-difficulty.amin())/(difficulty.amax()-difficulty.amin()).clamp_min(1e-20)
    tau=(epoch-1)/total_epochs
    weights=1-tau-(1-2*tau)*beta*normalized
    return weights,difficulty


def cognitive_pde(model,q,coef,epoch,total_epochs,beta=.001):
    r,dr,groups=copinn_residual(model,q,coef,True)
    weights,difficulty=cognitive_weights(r,dr,groups,epoch,total_epochs,beta)
    return (weights*r.square()).mean(),r.square().mean(),weights


def checks():
    torch.set_num_threads(4);torch.manual_seed(41)
    model=CoPINNField(41).double();assert sum(p.numel() for p in model.parameters())==8232
    coeff={'diffusion':116*200/1200**2}
    # Small Cartesian grid exercises the official marginal-gradient broadcasting.
    axes=[torch.tensor(v,dtype=torch.double,requires_grad=True) for v in [[.13,.61,.91],[.17,.49],[.23,.69]]]
    mesh=torch.meshgrid(*axes,indexing='ij');q=torch.stack(mesh,-1).reshape(-1,3)
    u=model(q)[:,0]
    grad=torch.autograd.grad(u.sum(),q,create_graph=True)[0]
    xx=torch.autograd.grad(grad[:,0].sum(),q,create_graph=True)[0][:,0]
    yy=torch.autograd.grad(grad[:,1].sum(),q,create_graph=True)[0][:,1]
    reference=grad[:,2]-coeff['diffusion']*(xx+yy)
    r,dr,groups=copinn_residual(model,q,coeff,True)
    torch.testing.assert_close(r,reference,rtol=1e-9,atol=1e-10)
    rd=torch.autograd.grad(reference.sum(),q,create_graph=True)[0]
    torch.testing.assert_close(dr,rd,rtol=1e-8,atol=1e-9)
    axis_grad=torch.autograd.grad(reference.square().mean(),axes,create_graph=True)
    dense_difficulty=torch.linalg.vector_norm(torch.stack(torch.meshgrid(*axis_grad,indexing='ij'),-1),dim=-1).flatten()
    _,difficulty=cognitive_weights(r,dr,groups,173,8000)
    torch.testing.assert_close(difficulty,dense_difficulty,rtol=1e-8,atol=1e-10)
    normalized=(dense_difficulty-dense_difficulty.amin())/(dense_difficulty.amax()-dense_difficulty.amin())
    tau=(173-1)/8000;v=1-tau-(1-2*tau)*.001*normalized
    exact=(v*reference.square()).mean();ours=(cognitive_weights(r,dr,groups,173,8000)[0]*r.square()).mean()
    params=list(model.parameters())
    a=torch.autograd.grad(exact,params);b=torch.autograd.grad(ours,params)
    max_gradient=max(float((x-y).abs().max()) for x,y in zip(a,b))
    for x,y in zip(a,b):torch.testing.assert_close(x,y,rtol=1e-7,atol=1e-9)
    # Sparse and repeated coordinates: same derivative of the actual sparse loss.
    xs=torch.tensor([.1,.6],dtype=torch.double,requires_grad=True);ys=torch.tensor([.2,.7],dtype=torch.double,requires_grad=True)
    ts=torch.tensor([.3,.8],dtype=torch.double,requires_grad=True)
    indices=torch.tensor([[0,0,0],[0,1,1],[1,0,0],[0,0,0]])
    sparse=torch.stack([xs[indices[:,0]],ys[indices[:,1]],ts[indices[:,2]]],1)
    rr,dd,gg=copinn_residual(model,sparse,coeff,True)
    sparse_u=model(sparse)[:,0]
    sparse_g=torch.autograd.grad(sparse_u.sum(),sparse,create_graph=True)[0]
    sparse_xx=torch.autograd.grad(sparse_g[:,0].sum(),sparse,create_graph=True)[0][:,0]
    sparse_yy=torch.autograd.grad(sparse_g[:,1].sum(),sparse,create_graph=True)[0][:,1]
    sparse_reference=sparse_g[:,2]-coeff['diffusion']*(sparse_xx+sparse_yy)
    gg_ref=torch.autograd.grad(sparse_reference.square().mean(),[xs,ys,ts],create_graph=True)
    direct=torch.linalg.vector_norm(torch.stack([gg_ref[a][indices[:,a]] for a in range(3)],1),dim=1)
    torch.testing.assert_close(cognitive_weights(rr,dd,gg,173,8000)[1],direct,rtol=1e-7,atol=1e-9)
    # Degenerate zero norm gets a finite subgradient; endpoint weights stay positive.
    for epoch in [1,4000,8000]:
        weights,_=cognitive_weights(r,dr,groups,epoch,8000);assert torch.isfinite(weights).all() and weights.min()>0
    return {'passed':True,'neural_parameters':8232,'modified_mlp_width':24,'rank':32,'layers':4,
        'residual_max_error':float((r-reference).detach().abs().max()),
        'residual_gradient_max_error':float((dr-rd).detach().abs().max()),
        'difficulty_dense_reference_max_error':float((difficulty-dense_difficulty).detach().abs().max()),
        'parameter_gradient_max_error':max_gradient,'sparse_repeated_coordinate_check':True,
        'weights_differentiated_not_detached':True,'beta':.001,
        'reference':'PyTorch dense Cartesian implementation of pinned official formulas, not a JAX runtime test'}


if __name__=='__main__':
    import json
    print(json.dumps(checks(),indent=2))
