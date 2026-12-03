"""
compleX-PINN 的骨干：单隐层 + Cauchy 激活，闭式 0–3 阶导数

    φ(z) = (λ₁z + λ₂)/(z² + d²)        z_j(ξ) = w_j·ξ + b_j   （对输入线性）
    ⇒ ∂^k y/∂ξ_a^k = Σ_j β_j φ^(k)(z_j) w_{a,j}^k              （闭式，无 autograd 嵌套）

φ^(k) 的解析式取自 pinn_tumor/cauchy_high_order.py（已对 sympy 与 autograd 双向验证）。
d 必须限底 0.05：φ^(k) ~ 1/d^(2k−1)，否则高阶导数在 float32 下溢出。

cos_in=True 时输入先过 cos(πξ)：z 对 cos 仍线性，导数依旧闭式，
且任何这样的函数在 ξ=0,1 的法向导数恒为零 ⇒ 硬无通量边界（不用罚项）。
"""
from __future__ import annotations

import numpy as np
import torch


def _phis(z, l1, l2, d, order):
    """返回 [φ, φ', …, φ^(order)]（逐神经元）。"""
    q = z * z + d * d
    d2, z2 = d * d, z * z
    out = [(l1 * z + l2) / q]
    if order >= 1:
        out.append((l1 * d2 - l1 * z2 - 2.0 * l2 * z) / (q * q))
    if order >= 2:
        out.append(2.0 * (-3.0 * l1 * d2 * z - l2 * d2 + l1 * z ** 3 + 3.0 * l2 * z2) / (q ** 3))
    if order >= 3:
        out.append(-6.0 * (l1 * d2 * d2 - 6.0 * l1 * d2 * z2 - 4.0 * l2 * d2 * z
                           + l1 * z2 * z2 + 4.0 * l2 * z ** 3) / (q ** 4))
    return out


class CauchyNet(torch.nn.Module):
    """单隐层 compleX-PINN。derivs() 一次前向给出值与各输入的 1–3 阶偏导。"""

    def __init__(self, H=256, n_in=1, n_out=2, seed=0):
        super().__init__()
        torch.manual_seed(seed)
        self.lin_in = torch.nn.Linear(n_in, H)
        self.l1 = torch.nn.Parameter(0.1 * torch.ones(H))
        self.l2 = torch.nn.Parameter(0.1 * torch.ones(H))
        self.d = torch.nn.Parameter(0.1 * torch.ones(H))
        self.lin_out = torch.nn.Linear(H, n_out)

    def forward(self, *inp, cos_in=False):
        feats = [torch.cos(np.pi * v) for v in inp] if cos_in else list(inp)
        z = self.lin_in(torch.cat(feats, 1))
        d = self.d.abs().clamp(min=0.05)
        return self.lin_out((self.l1 * z + self.l2) / (z * z + d * d))

    def derivs(self, *inp, order=2, cos_in=False):
        """→ (V, g) 其中 g[a][m] = ∂^(m+1) V / ∂inp[a]^(m+1)，每项形状 (M, n_out)。"""
        W = self.lin_in.weight; b = self.lin_in.bias
        ws = [W[:, k:k + 1].T for k in range(len(inp))]
        if cos_in:
            pi = float(np.pi)
            feats = [torch.cos(pi * v) for v in inp]
            fx = [[-pi * torch.sin(pi * v), -pi * pi * torch.cos(pi * v), pi ** 3 * torch.sin(pi * v)] for v in inp]
        else:
            feats = list(inp); fx = None
        z = torch.cat(feats, 1) @ W.T + b
        l1, l2, d = self.l1, self.l2, self.d.abs().clamp(min=0.05)
        p = _phis(z, l1, l2, d, order)
        beta = self.lin_out.weight.T; beta0 = self.lin_out.bias
        agg = lambda pk, w, e: (pk * w ** e) @ beta
        V = p[0] @ beta + beta0
        g = []
        for a, w in enumerate(ws):
            da = []
            if fx is None:                                    # z 对输入线性：只剩单项
                for m in range(1, order + 1):
                    da.append(agg(p[m], w, m))
            else:                                             # z = W·cos(πξ)：Faà di Bruno 展开
                u1, u2, u3 = fx[a]
                d1 = agg(p[1], w, 1) * u1
                da.append(d1)
                if order >= 2:
                    d2 = agg(p[2], w, 2) * u1 ** 2 + agg(p[1], w, 1) * u2
                    da.append(d2)
                if order >= 3:
                    d3 = (agg(p[3], w, 3) * u1 ** 3 + 3.0 * agg(p[2], w, 2) * u1 * u2
                          + agg(p[1], w, 1) * u3)
                    da.append(d3)
            g.append(da)
        return V, g


def check(order=3, cos_in=False, H=32, n_in=2, n_out=2, tol=1e-10):
    """闭式导数 vs autograd（float64）。返回每阶的最大相对误差。"""
    net = CauchyNet(H=H, n_in=n_in, n_out=n_out).double()
    inp = [torch.rand(7, 1, dtype=torch.double, requires_grad=True) for _ in range(n_in)]
    V, g = net.derivs(*inp, order=order, cos_in=cos_in)
    Va = net(*inp, cos_in=cos_in)
    G = lambda o, v: torch.autograd.grad(o.sum(), v, create_graph=True)[0]
    errs = {"V": float((V - Va).abs().max())}
    for a, v in enumerate(inp):
        cur = Va
        for m in range(order):
            cur = torch.cat([G(cur[:, c:c + 1], v) for c in range(n_out)], 1)
            e = float((g[a][m] - cur).abs().max() / max(float(cur.abs().max()), 1e-12))
            errs[f"d{m+1}/dx{a}"] = e
    assert max(errs.values()) < tol, errs
    return errs


if __name__ == "__main__":
    for ci in (False, True):
        print(f"cos_in={ci}: " + "  ".join(f"{k} {v:.1e}" for k, v in check(cos_in=ci).items()))
