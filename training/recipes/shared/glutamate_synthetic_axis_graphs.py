"""Static-coordinate interfaces for existing CoPINN/SPINN/CWP algorithms.

Only coordinate factor tables/padding change; all parameter-dependent factors,
forward JVPs, cognitive gradients and pointwise CWP updates are recomputed.
"""
import torch
from torch.func import jvp
from glutamate_synthetic_graphs import PlainGraph
from glutamate_product_axis_evaluation import FixedAxes
from glutamate_copinn import cognitive_weights
from glutamate_cwp_notebook import residual,update_weights,weighted_loss


class CoGraph(PlainGraph):
    def __init__(self,model,coords,times,values,diffusion,**kwargs):
        self.axes=FixedAxes(coords,times);n=kwargs.get('npde',2048)
        self.raw_axes=[self.axes.x[:,None],self.axes.y[:,None],torch.full((n,1),.5,device=coords.device,dtype=coords.dtype)]
        self.inverses=[torch.zeros(n,device=coords.device,dtype=torch.long) for _ in range(3)]
        self.epoch=torch.ones((),device=coords.device,dtype=coords.dtype);self.total=8000
        super().__init__(model,coords,times,values,diffusion,**kwargs)

    def data_prediction(self,fi):
        factors=[net(self.model.feature(raw[:,None],i)) for i,(net,raw) in enumerate(zip(self.model.axes,[self.axes.x,self.axes.y,self.times]))]
        return (factors[0][self.axes.x_index[self.pixels]]*factors[1][self.axes.y_index[self.pixels]]*factors[2][fi]).sum(1)

    def set_pde(self,q,epoch=None):
        self.q.copy_(q)
        self.inverses[0].copy_(torch.searchsorted(self.axes.x,q[:,0].contiguous()))
        self.inverses[1].copy_(torch.searchsorted(self.axes.y,q[:,1].contiguous()))
        raw,inverse=torch.unique(q[:,2],sorted=True,return_inverse=True)
        self.raw_axes[2][:len(raw),0].copy_(raw);self.inverses[2].copy_(inverse)
        if epoch is not None:self.epoch.fill_(epoch)

    def pde_loss(self):
        jets=[]
        for i,(net,raw,inv,order) in enumerate(zip(self.model.axes,self.raw_axes,self.inverses,[3,3,2])):
            jets.append([j[inv] for j in net.jet(self.model.feature(raw,i),order,self.model.space_scale if i<2 else 1.)])
        x,y,t=jets;d=self.diffusion
        r=(x[0]*y[0]*t[1]-d*(x[2]*y[0]+x[0]*y[2])*t[0]).sum(1)
        rx=(x[1]*y[0]*t[1]-d*(x[3]*y[0]+x[1]*y[2])*t[0]).sum(1)
        ry=(x[0]*y[1]*t[1]-d*(x[2]*y[1]+x[0]*y[3])*t[0]).sum(1)
        rt=(x[0]*y[0]*t[2]-d*(x[2]*y[0]+x[0]*y[2])*t[1]).sum(1)
        groups=[(len(raw),inv) for raw,inv in zip(self.raw_axes,self.inverses)]
        self.cognitive,_=cognitive_weights(r,torch.stack([rx,ry,rt],1),groups,self.epoch,self.total,.001)
        self.raw_pde=r.square().mean();return (self.cognitive*r.square()).mean()


class SPGraph(PlainGraph):
    def __init__(self,model,coords,times,values,diffusion,**kwargs):
        self.axes=FixedAxes(coords,times);n=kwargs.get('npde',2048);width=max(len(self.axes.x),len(self.axes.y),len(times))
        self.data_axes=torch.stack([torch.cat([a,a[:1].expand(width-len(a))])[:,None] for a in [self.axes.x,self.axes.y,times]])
        self.raw=torch.full((3,16,1),.5,device=coords.device,dtype=coords.dtype)
        self.inverses=[torch.zeros(n,device=coords.device,dtype=torch.long) for _ in range(3)]
        super().__init__(model,coords,times,values,diffusion,**kwargs)

    def data_prediction(self,fi):
        values=self.model.apply_axes(self.data_axes,self.model.packed_layers())
        return (values[0][self.axes.x_index[self.pixels]]*values[1][self.axes.y_index[self.pixels]]*values[2][fi]).sum(1)

    def set_pde(self,q,epoch=None):
        self.q.copy_(q)
        for i in range(3):
            raw,inv=torch.unique(q[:,i],sorted=True,return_inverse=True);assert len(raw)<=16
            self.raw[i].copy_(torch.cat([raw,raw[:1].expand(16-len(raw))])[:,None]);self.inverses[i].copy_(inv)

    def pde_loss(self):
        packed=self.model.packed_layers();f=lambda a:self.model.apply_axes(a,packed)
        first=lambda a:jvp(f,(a,),(torch.ones_like(a),))
        (v,g),(_,gg)=jvp(first,(self.raw,),(torch.ones_like(self.raw),))
        x,y,t=[[a[i][self.inverses[i]] for a in [v,g,gg]] for i in range(3)]
        r=(x[0]*y[0]*t[1]-self.diffusion*(x[2]*y[0]+x[0]*y[2])*t[0]).sum(1)
        self.raw_pde=r.square().mean();return self.raw_pde


class CWPGraph(PlainGraph):
    def __init__(self,model,coords,times,values,diffusion,**kwargs):
        n=kwargs.get('npde',2048)
        self.dual=torch.full((n,),1/n,device=coords.device,dtype=coords.dtype)
        self.near=torch.full((n,5,3),.5,device=coords.device,dtype=coords.dtype)
        super().__init__(model,coords,times,values,diffusion,**kwargs)
        self.dual.fill_(1/n) # Warmup/capture must not consume adaptive-weight updates.

    def pde_loss(self):
        r=residual(self.model,self.q,{'diffusion':self.diffusion})
        self.neighbor_r=residual(self.model,self.near.reshape(-1,3),{'diffusion':self.diffusion},False).reshape(len(self.q),5)
        with torch.no_grad():
            smooth=torch.cat([r.detach().reshape(-1,1),self.neighbor_r],1).abs().mean(1)
            total=smooth.sum();positive=total>0
            safe=torch.where(positive,total,torch.ones_like(total))
            target=torch.where(positive,len(self.q)*smooth/safe,torch.ones_like(smooth))
            self.dual.copy_(.999*self.dual+.001*target)
        self.raw_pde=r.square().mean();return weighted_loss(self.dual,r)
