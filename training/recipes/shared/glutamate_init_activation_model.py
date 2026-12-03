"""Paired initialization/activation ablations; the product structure stays fixed."""
import hashlib
import numpy as np
import torch
from cauchy import _phis

VARIANTS = {
    'A': ('observed_intensity_mixture', 'trainable_cauchy', 8193),
    'B': ('observed_uniform', 'trainable_cauchy', 8193),
    'C': ('domain_uniform', 'trainable_cauchy', 8193),
    'D': ('domain_uniform', 'fixed_cauchy', 3585),
    'E': ('domain_uniform', 'fixed_scale_tanh', 3585),
}


def tensor_sha(value):
    a = value.detach().contiguous().cpu().numpy()
    return hashlib.sha256(str((a.shape, str(a.dtype))).encode()+a.tobytes()).hexdigest()


class AblationField(torch.nn.Module):
    def __init__(self, variant, seed, space_scale=4., center_space=True):
        super().__init__()
        self.variant = variant
        self.space_scale, self.center_space = float(space_scale), bool(center_space)
        torch.manual_seed(seed)
        self.w = torch.nn.Parameter(.5+1.5*torch.rand(512, 3))
        self.b = torch.nn.Parameter(torch.zeros(512, 3))
        for name, value in [('l1', 0.), ('l2', .09), ('d', .3)]:
            tensor = torch.full((512, 3), value)
            if variant in 'ABC':
                self.register_parameter(name, torch.nn.Parameter(tensor))
            else:
                self.register_buffer(name, tensor)
        self.beta = torch.nn.Parameter(torch.randn(512)*.001)
        self.beta0 = torch.nn.Parameter(torch.zeros(1))
        assert sum(p.numel() for p in self.parameters() if p.requires_grad) == VARIANTS[variant][2]

    def features(self, q):
        return torch.cat([(q[:, :2]-(.5 if self.center_space else 0.))*self.space_scale, q[:, 2:3]], 1)

    def initialize_observed_centres(self, coords, times, values, seed):
        """Only A reads intensities; B reads observed coordinates/times; CDE read neither."""
        torch.manual_seed(seed+20261024)
        with torch.no_grad():
            if self.variant == 'A':
                energy = values.detach().flatten().square()
                probability = .5/energy.numel()+.5*energy/energy.sum().clamp_min(1e-20)
                ids = torch.multinomial(probability, 512, replacement=True)
                q = torch.cat([coords[ids % len(coords)], times[ids//len(coords), None]], 1)
            elif self.variant == 'B':
                probability = torch.full((len(times)*len(coords),), 1./(len(times)*len(coords)), device=coords.device)
                ids = torch.multinomial(probability, 512, replacement=True)
                q = torch.cat([coords[ids % len(coords)], times[ids//len(coords), None]], 1)
            else:
                q = torch.rand(512, 3, device=self.w.device, dtype=self.w.dtype)
            self.b.copy_(-self.features(q)*self.w)
        return {'initialization': VARIANTS[self.variant][0], 'activation': VARIANTS[self.variant][1],
                'centre_sha256': tensor_sha(q), 'common_parameters': {
                    k: tensor_sha(getattr(self, k)) for k in ('w', 'b', 'beta', 'beta0')},
                'intensity_access': self.variant == 'A', 'held_intensity_access': False}

    def phis(self, z, order):
        if self.variant != 'E':
            return _phis(z, self.l1, self.l2, self.d.abs().clamp(min=.05), order)
        p = torch.tanh(z/.3)
        if order == 0:
            return [p]
        p1 = (1-p.square())/.3
        p2 = -2*p*(1-p.square())/(.3**2)
        return [p, p1, p2]

    def forward(self, q):
        z = self.features(q)[:, None, :]*self.w+self.b
        return (self.phis(z, 0)[0].prod(2)*self.beta).sum(1, keepdim=True)+self.beta0


def ablation_operator(model, q, coef, curvature=False):
    z = model.features(q)[:, None, :]*model.w+model.b
    p, p1, p2 = model.phis(z, 2)
    value_t = p[:, :, 0]*p[:, :, 1]*p1[:, :, 2]*model.w[:, 2]
    lap = (p2[:, :, 0]*model.w[:, 0].square()*p[:, :, 1] +
           p[:, :, 0]*p2[:, :, 1]*model.w[:, 1].square())*p[:, :, 2]*model.space_scale**2
    r = ((value_t-coef['diffusion']*lap)*model.beta).sum(1, keepdim=True)
    tt = (p[:, :, 0]*p[:, :, 1]*p2[:, :, 2]*model.w[:, 2].square()*model.beta).sum(1, keepdim=True)
    return r, tt


def checks():
    torch.set_num_threads(4)
    rows = []
    models = {}
    coords = torch.tensor([[.1, .2], [.7, .8]], dtype=torch.double)
    times = torch.tensor([0., 1.], dtype=torch.double)
    values = torch.tensor([[1., .2], [.1, .3]], dtype=torch.double)
    for v in VARIANTS:
        m = AblationField(v, 17).double()
        audit = m.initialize_observed_centres(coords, times, values, 17)
        models[v] = m
        q = torch.tensor(np.random.default_rng(42).random((23, 3)), dtype=torch.double, requires_grad=True)
        coef = {'diffusion': 116.*200/1200**2}
        closed, ctt = ablation_operator(m, q, coef, True)
        out = m(q)
        first = torch.autograd.grad(out.sum(), q, create_graph=True)[0]
        second = [torch.autograd.grad(first[:, i].sum(), q, create_graph=True)[0][:, i:i+1] for i in range(3)]
        auto = first[:, 2:3]-coef['diffusion']*(second[0]+second[1])
        torch.testing.assert_close(closed, auto, rtol=1e-9, atol=1e-10)
        torch.testing.assert_close(ctt, second[2], rtol=1e-9, atol=1e-10)
        params = list(m.parameters())
        def grad(loss):
            gs = torch.autograd.grad(loss, params, allow_unused=True, retain_graph=True)
            return torch.cat([(torch.zeros_like(p) if g is None else g).flatten() for p, g in zip(params, gs)])
        g1, g2 = grad(closed.square().mean()+out.square().mean()), grad(auto.square().mean()+m(q).square().mean())
        torch.testing.assert_close(g1, g2, rtol=1e-8, atol=1e-9)
        rows.append({'variant': v, 'trainable_parameters': sum(p.numel() for p in params),
                     'residual_max_error': float((closed-auto).detach().abs().max()),
                     'parameter_gradient_max_error': float((g1-g2).abs().max()), 'initialization': audit})
    for v in 'DE':
        for name in ('w', 'b', 'beta', 'beta0'):
            torch.testing.assert_close(getattr(models['C'], name), getattr(models[v], name), rtol=0, atol=0)
    # Domain and unweighted-observation variants must ignore the values.
    for v in 'BCDE':
        other = AblationField(v, 17).double()
        other.initialize_observed_centres(coords, times, values*100+1., 17)
        torch.testing.assert_close(models[v].b, other.b, rtol=0, atol=0)
    return {'passed': True, 'paired_CDE_common_parameters_exact': True,
            'B_C_D_E_ignore_intensities': True, 'checks': rows}
