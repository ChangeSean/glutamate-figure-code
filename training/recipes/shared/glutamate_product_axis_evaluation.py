"""Exact per-axis evaluation of the existing Product Cauchy network.

Only fixed coordinate tables are cached. Parameter-dependent factors are rebuilt
every step, and the original paired samples (not a new Cartesian loss) are used.
"""
import torch


class FixedAxes:
    def __init__(self, coords, observed_times):
        # Build once outside the measured training step; no per-step unique/sort.
        self.x, self.x_index = torch.unique(coords[:,0], sorted=True, return_inverse=True)
        self.y, self.y_index = torch.unique(coords[:,1], sorted=True, return_inverse=True)
        self.times = observed_times


def axis_factors(model, raw, axis, derivative=0):
    if model.variant not in 'ABC':
        raise ValueError('This evaluator is for trainable Cauchy variants A/B/C')
    scale = model.space_scale if axis < 2 else 1.
    shift = .5 if axis < 2 and model.center_space else 0.
    w = model.w[:,axis]
    z = ((raw-shift)*scale)[:,None]*w+model.b[:,axis]
    l1,l2 = model.l1[:,axis],model.l2[:,axis]
    d = model.d[:,axis].abs().clamp(min=.05)
    z2,d2 = z*z,d*d
    denominator = z2+d2
    p = (l1*z+l2)/denominator
    if derivative == 0:
        return p
    if derivative == 1:
        first = (l1*d2-l1*z2-2*l2*z)/(denominator*denominator)
        return p, first*w*scale
    if derivative == 2:
        second = 2*(-3*l1*d2*z-l2*d2+l1*z**3+3*l2*z2)/(denominator**3)
        return p, second*w.square()*scale**2
    raise ValueError(derivative)


def sampled_predictions_and_residual(model, axes, pixels, frames, pde_pixels=None, pde_times=None, diffusion=0.):
    """Exact data predictions and PDE residual for unchanged sampled indices."""
    if pde_pixels is None:
        x = axis_factors(model, axes.x, 0)
        y = axis_factors(model, axes.y, 1)
    else:
        x,xx = axis_factors(model, axes.x, 0, 2)
        y,yy = axis_factors(model, axes.y, 1, 2)
    t = axis_factors(model, axes.times, 2)
    prediction = (x[axes.x_index[pixels]]*y[axes.y_index[pixels]]*t[frames]*model.beta).sum(1,keepdim=True)+model.beta0
    if pde_pixels is None:
        return prediction, None
    t,dt = axis_factors(model,pde_times.reshape(-1),2,1)
    xi,yi = axes.x_index[pde_pixels],axes.y_index[pde_pixels]
    r = ((x[xi]*y[yi]*dt-diffusion*(xx[xi]*y[yi]+x[xi]*yy[yi])*t)*model.beta).sum(1,keepdim=True)
    return prediction,r


def full_observed_predictions(model, axes):
    """All fixed pixels x observed times, by one factor contraction (no full 3D features)."""
    x=axis_factors(model,axes.x,0)
    y=axis_factors(model,axes.y,1)
    t=axis_factors(model,axes.times,2)
    spatial=x[axes.x_index]*y[axes.y_index]*model.beta
    return t@spatial.T+model.beta0
