"""Product-only fused Cauchy jets and analytic parameter gradients.

Same mathematical data/PDE losses. Double backward and input-coordinate gradients
are intentionally outside this training-only operator's interface.
"""
import torch
from product_cauchy_cuda_runtime import get_module
from glutamate_graph_training import GraphForwardBackward
from glutamate_synthetic_graphs import ProductGraph


class FusedProductLoss(torch.autograd.Function):
    @staticmethod
    def forward(ctx,w,b,l1,l2,d,beta,beta0,xs,ys,times,pixels,frames,pde,pde_times,xmap,ymap,values,diffusion):
        module=get_module(w.dtype);R=len(beta);NX,NY,NT=len(xs),len(ys),len(times);ND,NP=len(pixels),len(pde)
        tape=w.new_empty((NX+NY+NT+NP,12,R));ds=w.new_empty(ND);ps=w.new_empty(NP);dg=w.new_empty(ND);pg=w.new_empty(NP)
        module.launch('make_tape',((tape.shape[0]*R+255)//256,1,1),(256,1,1),[w,b,l1,l2,d,xs,ys,times,pde_times,tape,R,NX,NY,NT,NP])
        module.launch('point_values',(ND+NP,1,1),(256,1,1),[tape,beta,beta0,pixels,frames,pde,xmap,ymap,values,ds,ps,dg,pg,R,NX,NY,NT,ND,NP,values.shape[1],values.stride(0),values.stride(1),float(diffusion)])
        ctx.save_for_backward(tape,beta,dg,pg,pixels,frames,pde,xmap,ymap)
        ctx.dims=(R,NX,NY,NT,ND,NP);ctx.diffusion=float(diffusion)
        return ds.mean(),ps.mean()

    @staticmethod
    def backward(ctx,gd,gp):
        tape,beta,dg,pg,pixels,frames,pde,xmap,ymap=ctx.saved_tensors
        module=get_module(tape.dtype);R,NX,NY,NT,ND,NP=ctx.dims;tiles=(ND+NP+127)//128
        partial=tape.new_empty((tiles,16,R));biaspartial=tape.new_empty(tiles)
        grads=[tape.new_empty((R,3)) for _ in range(5)]+[tape.new_empty(R),tape.new_empty(1)]
        module.launch('parameter_partials',((R+31)//32,tiles,1),(32,4,1),[tape,beta,dg,pg,gd.contiguous(),gp.contiguous(),pixels,frames,pde,xmap,ymap,partial,biaspartial,R,NX,NY,NT,ND,NP,ctx.diffusion])
        module.launch('reduce_parameters',((16*R+1+255)//256,1,1),(256,1,1),[partial,biaspartial,*grads,R,tiles])
        return (*grads,*([None]*11))


def fused_losses(model,axes,values,pixels,frames,pde,pde_times,diffusion):
    assert model.variant=='A' and model.space_scale==4. and model.center_space
    return FusedProductLoss.apply(model.w,model.b,model.l1,model.l2,model.d,model.beta,model.beta0,
        axes.x,axes.y,axes.times,pixels,frames,pde,pde_times.reshape(-1),axes.x_index,axes.y_index,values,float(diffusion))


class FusedGraphForwardBackward(GraphForwardBackward):
    def _compute(self):
        self.model.zero_grad(set_to_none=False)
        frames=(self.quantiles*len(self.axes.times)).long().clamp_max(len(self.axes.times)-1)
        self.data_loss,self.pde_loss=fused_losses(self.model,self.axes,self.values,self.pixels,frames,self.pde_pixels,self.pde_times,self.diffusion)
        self.loss=self.data_loss+self.pde_weight*self.pde_loss
        self.loss.backward()


class FusedProductGraph(ProductGraph):
    """Identical sampled objective and optimizer interface; only Product kernels change."""
    def compute(self):
        assert self.joint, 'This checked adapter is for PDE-active real-data training'
        self.model.zero_grad(set_to_none=False)
        fi=(self.quantiles*len(self.times)).long().clamp_max(len(self.times)-1)
        self.data_loss,self.raw_pde=fused_losses(self.model,self.axes,self.values,self.pixels,fi,self.ids,self.pde_times,self.diffusion)
        self.method_pde=self.raw_pde
        self.loss=self.data_loss+self.weight*self.raw_pde
        self.loss.backward()
