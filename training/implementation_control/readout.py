"""Post-fit calibration and inference for the matched AE2 experiment."""
from contextlib import contextmanager
import time
import numpy as np
import torch

POST = {'gain_ridge': .001, 'offset_ridge': .01, 'gain_bounds': [.25, 4.]}

@contextmanager
def phase(stages, name, synchronize):
    start = time.perf_counter()
    yield
    synchronize()
    stages[name] = time.perf_counter() - start


def postfit(p, y, family):
    if family == 'identity': return np.ones(p.shape[1]), np.zeros(p.shape[1])
    if family == 'static_offset': return np.ones(p.shape[1]), (y-p).mean(0)/(1+POST['offset_ridge'])
    axis = None if family == 'global_affine' else 0
    mp = p.mean(axis); my = y.mean(axis); mpp = (p*p).mean(axis); mpy = (p*y).mean(axis)
    la, lb = POST['gain_ridge'], POST['offset_ridge']
    gain = ((mpy+la)*(1+lb)-mp*my)/((mpp+la)*(1+lb)-mp*mp)
    gain = np.clip(gain, *POST['gain_bounds']); offset = (my-gain*mp)/(1+lb)
    return np.asarray(gain), np.asarray(offset)


def prediction(model,method,coords,times):
    assert method == 'traditional'
    # Generic efficient inference is also given to the pointwise baselines.
    n=len(coords);parts=[]
    with torch.no_grad():
        for lo in range(0,n*len(times),65536):
            ids=torch.arange(lo,min(lo+65536,n*len(times)),device=coords.device)
            q=torch.cat([coords[ids%n],times[ids//n,None]],1);parts.append(model(q).reshape(-1))
        return torch.cat(parts).reshape(len(times),n).cpu().numpy()
