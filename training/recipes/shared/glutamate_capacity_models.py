"""Capacity controls: existing algorithms with wider/deeper backbones only."""
import torch
from glutamate_cwp_notebook import CWPField, residual
from glutamate_copinn import CoPINNField, copinn_residual
from glutamate_spinn import SPINNField, spinn_residual

ARCHITECTURES = {
    'standard_large': {'mlp_width': 128, 'mlp_layers': 3, 'axis_width': 64, 'rank': 64, 'axis_layers': 4},
    'wide_deep': {'mlp_width': 256, 'mlp_layers': 5, 'axis_width': 128, 'rank': 128, 'axis_layers': 5},
}
METHODS = ['traditional', 'ropinn', 'copinn', 'spinn', 'cwp']


class SizedTanh(CWPField):
    def __init__(self, seed, width, layers):
        torch.nn.Module.__init__(self)
        torch.manual_seed(seed)
        modules = []; n = 3
        for _ in range(layers):
            modules += [torch.nn.Linear(n, width), torch.nn.Tanh()]; n = width
        output = torch.nn.Linear(n, 1); modules.append(output)
        self.net = torch.nn.Sequential(*modules)
        torch.nn.init.xavier_uniform_(output.weight, gain=.01)
        torch.nn.init.zeros_(output.bias)


def make_model(method, seed, data, capacity):
    cfg = ARCHITECTURES[capacity]
    if method in ['copinn', 'spinn']:
        cls = CoPINNField if method == 'copinn' else SPINNField
        model = cls(seed, width=cfg['axis_width'], rank=cfg['rank'], layers=cfg['axis_layers'])
    else:
        model = SizedTanh(seed, cfg['mlp_width'], cfg['mlp_layers'])
    count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return model, {'architecture': cfg, 'capacity': capacity, 'neural_parameters': count,
                   'initialization': 'unchanged family-specific initialization; larger layer dimensions only'}


def checks():
    torch.set_num_threads(4)
    rows = []
    for capacity in ARCHITECTURES:
        paired = {}
        for method in METHODS:
            model, audit = make_model(method, 0, None, capacity)
            paired[method] = model.state_dict()
            model = model.double()
            q = torch.tensor([[.19,.27,.31],[.57,.68,.71],[.81,.42,.91]], dtype=torch.double, requires_grad=True)
            coef = {'diffusion': .017}
            reference = residual(model, q, coef)
            if method == 'copinn': actual = copinn_residual(model, q, coef, False)[0][:,None]
            elif method == 'spinn': actual = spinn_residual(model, q, coef)
            else: actual = reference
            torch.testing.assert_close(actual, reference, rtol=1e-8, atol=1e-10)
            params = list(model.parameters())
            ga = torch.autograd.grad(actual.square().mean(), params, allow_unused=True, retain_graph=True)
            gb = torch.autograd.grad(reference.square().mean(), params, allow_unused=True)
            for p, a, b in zip(params, ga, gb):
                a = torch.zeros_like(p) if a is None else a
                b = torch.zeros_like(p) if b is None else b
                torch.testing.assert_close(a, b, rtol=1e-7, atol=1e-9)
            rows.append({'capacity':capacity,'method':method,**audit,
                         'residual_max_error':float((actual-reference).abs().max().detach()),'gradient_check':True})
        for a,b in [('traditional','ropinn'),('traditional','cwp'),('copinn','spinn')]:
            assert all(torch.equal(v,paired[b][k]) for k,v in paired[a].items())
    return {'passed':True,'paired_initialization':True,'models':rows}
