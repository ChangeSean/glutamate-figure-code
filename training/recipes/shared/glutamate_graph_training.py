"""CUDA capture of the SAME Product forward/backward, with ordinary Adam outside.

No optimizer, sampler, schedule or PDE change. Static batch buffers are updated
before replay; parameter-dependent factors and gradients are recomputed each time.
"""
import torch
from glutamate_product_axis_evaluation import sampled_predictions_and_residual


class GraphForwardBackward:
    def __init__(self,model,axes,values,diffusion,pde_weight,data_batch=4096,pde_batch=2048):
        assert next(model.parameters()).is_cuda
        device=values.device;dtype=values.dtype
        self.model,self.axes,self.values=model,axes,values
        self.diffusion,self.pde_weight=float(diffusion),float(pde_weight)
        self.pixels=torch.zeros(data_batch,dtype=torch.long,device=device)
        self.quantiles=torch.zeros(data_batch,dtype=dtype,device=device)
        self.pde_pixels=torch.zeros(pde_batch,dtype=torch.long,device=device)
        self.pde_times=torch.full((pde_batch,1),.5,dtype=dtype,device=device)
        # Warm autograd/allocator on a separate stream, without optimizer updates.
        stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):self._compute()
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        self.graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):self._compute()
        torch.cuda.synchronize()
        self._grad_buffers=tuple(p.grad for p in self.model.parameters())

    def _compute(self):
        # These gradient storage addresses must stay alive for the captured graph.
        self.model.zero_grad(set_to_none=False)
        frames=(self.quantiles*len(self.axes.times)).long().clamp_max(len(self.axes.times)-1)
        p,r=sampled_predictions_and_residual(self.model,self.axes,self.pixels,frames,self.pde_pixels,self.pde_times,self.diffusion)
        self.data_loss=(p.reshape(-1)-self.values[frames,self.pixels]).square().mean()
        self.pde_loss=r.square().mean()
        self.loss=self.data_loss+self.pde_weight*self.pde_loss
        self.loss.backward()

    def set_batch(self,pixels,quantiles,pde_pixels,pde_times):
        self.pixels.copy_(pixels);self.quantiles.copy_(quantiles)
        self.pde_pixels.copy_(pde_pixels);self.pde_times.copy_(pde_times.reshape(-1,1))

    def replay(self):
        self.graph.replay()
        return self.data_loss,self.pde_loss,self.loss
