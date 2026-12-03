"""Common capture wrapper; methods retain their own differentiable objectives."""
import torch
from glutamate_cwp_notebook import residual
from glutamate_product_axis_evaluation import sampled_predictions_and_residual


class CaptureBase:
    def capture(self):
        stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):self.compute()
        torch.cuda.current_stream().wait_stream(stream);torch.cuda.synchronize()
        self.graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):self.compute()
        torch.cuda.synchronize();self._grad_buffers=tuple(p.grad for p in self.model.parameters())

    def replay(self):
        self.graph.replay();return self.data_loss,self.raw_pde,self.loss


class PlainGraph(CaptureBase):
    """Traditional/RoPINN kernel; regional sample adaptation remains outside."""
    def __init__(self,model,coords,times,values,diffusion,joint=True,ndata=4096,npde=2048,capture=True):
        self.model,self.coords,self.times,self.values=model,coords,times,values
        self.diffusion,self.joint=float(diffusion),bool(joint)
        self.pixels=torch.zeros(ndata,device=coords.device,dtype=torch.long)
        self.quantiles=torch.zeros(ndata,device=coords.device,dtype=coords.dtype)
        self.q=torch.full((npde,3),.5,device=coords.device,dtype=coords.dtype)
        self.weight=torch.tensor(.01,device=coords.device,dtype=coords.dtype)
        if capture:self.capture()

    def set_data(self,pixels,quantiles,weight):
        self.pixels.copy_(pixels);self.quantiles.copy_(quantiles);self.weight.fill_(weight)

    def set_pde(self,q,epoch=None):self.q.copy_(q)

    def data_prediction(self,fi):
        q=torch.cat([self.coords[self.pixels],self.times[fi,None]],1)
        return self.model(q).reshape(-1)

    def pde_loss(self):
        r=residual(self.model,self.q,{'diffusion':self.diffusion});self.raw_pde=r.square().mean();return self.raw_pde

    def compute(self):
        self.model.zero_grad(set_to_none=False)
        fi=(self.quantiles*len(self.times)).long().clamp_max(len(self.times)-1)
        self.data_loss=(self.data_prediction(fi)-self.values[fi,self.pixels]).square().mean()
        self.raw_pde=self.data_loss.new_zeros(())
        self.method_pde=self.pde_loss() if self.joint else self.raw_pde
        self.loss=self.data_loss+self.weight*self.method_pde;self.loss.backward()


class ProductGraph(PlainGraph):
    def __init__(self,*args,axes,**kwargs):
        self.axes=axes
        super().__init__(*args,**kwargs)
        if not hasattr(self,'ids'):
            self.ids=torch.zeros(len(self.q),device=self.q.device,dtype=torch.long)
            self.pde_times=self.q[:,2:3].contiguous()

    def set_indices(self,ids,times):
        self.ids.copy_(ids);self.pde_times.copy_(times.reshape(-1,1))

    def capture(self):
        self.ids=torch.zeros(len(self.q),device=self.q.device,dtype=torch.long)
        self.pde_times=self.q[:,2:3].contiguous()
        super().capture()

    def compute(self):
        self.model.zero_grad(set_to_none=False)
        fi=(self.quantiles*len(self.times)).long().clamp_max(len(self.times)-1)
        p,r=sampled_predictions_and_residual(self.model,self.axes,self.pixels,fi,self.ids if self.joint else None,self.pde_times if self.joint else None,self.diffusion)
        self.data_loss=(p.reshape(-1)-self.values[fi,self.pixels]).square().mean()
        self.raw_pde=r.square().mean() if r is not None else self.data_loss.new_zeros(())
        self.method_pde=self.raw_pde;self.loss=self.data_loss+self.weight*self.raw_pde;self.loss.backward()
