"""agrnu_core.py: the AGRNU unit, static baselines and the two architectures of the morphology grid.

SeqNet is attn_toy.AttnNet generalised to any input size and read-out, with the same parameter names: loaded with an
AttnNet state_dict it gives the same outputs. ConvNet is the unnormalised MNIST CNN: every conv is followed by AGRNU with
its stage-1 RMS norm across channels, or by the same RMS norm and a static activation.
"""
import torch, torch.nn as nn, torch.nn.functional as F

ACTS = ('agrnu', 'agrnu_frozen', 'gelu', 'silu', 'mish')
SHAPE_NAMES = ('tau', 'p', 'gain', 'a', 'b', 'gamma', 'c_raw')
INIT = dict(tau=0., p=0., gain=1., a=1e-2, b=0., gamma=1., c_raw=5.)

def rms_norm(z, dim):
    return z / ((z.pow(2).mean(dim, keepdim=True) + 1e-8).sqrt() + 1e-6)

class AGRNU(nn.Module):
    """one set of 7 parameters per unit. shape: parameter shape; norm_dim: dimension of the stage-1 RMS norm (None: no stage 1);
    spatial: units index dim 1 of (B, C, H, W) inputs; frozen: shape parameters get no gradient (the frozen-at-init control)"""
    def __init__(self, shape, norm_dim=None, spatial=False, frozen=False):
        super().__init__()
        for k in SHAPE_NAMES: setattr(self, k, nn.Parameter(torch.full(shape, float(INIT[k])), requires_grad=not frozen))
        self.norm_dim, self.spatial, self.capture, self._cap = norm_dim, spatial, False, []
    def _v(self, t): return t.view(1, -1, 1, 1) if self.spatial else t
    def forward(self, z):
        if self.norm_dim is not None: z = rms_norm(z, self.norm_dim)
        if self.capture: self._cap.append(z.detach())            # the unit's input before gamma, for the census
        z = z * self._v(self.gamma); c = F.softplus(self._v(self.c_raw)); zc = c * torch.tanh(z / c)
        gate = torch.tanh((z - F.softplus(self._v(self.tau))) * F.softplus(self._v(self.p)))
        return gate * torch.sigmoid(z) * self._v(self.gain) + torch.tanh(self._v(self.a) * z + self._v(self.b)) * zc

class Static(nn.Module):
    """GELU / SiLU / Mish, with the same RMS norm wherever AGRNU would have its stage 1"""
    def __init__(self, kind, norm_dim=None):
        super().__init__(); self.kind, self.norm_dim = kind, norm_dim
    def forward(self, z):
        if self.norm_dim is not None: z = rms_norm(z, self.norm_dim)
        return {'gelu': F.gelu, 'silu': F.silu, 'mish': F.mish}[self.kind](z)

def make_act(act, shape, norm_dim=None, spatial=False):
    if act in ('agrnu', 'agrnu_frozen'): return AGRNU(shape, norm_dim, spatial, frozen=(act == 'agrnu_frozen'))
    return Static(act, norm_dim)

class Attn(nn.Module):
    """AGRNU linear attention head(s): S_t = g_t S_{t-1} + phi_k(k_t) v_t^T,  o_t = S_t^T phi_q(q_t)"""
    def __init__(self, d_in, H, hd, d_out, act):
        super().__init__(); self.H, self.hd = H, hd
        self.q, self.k, self.v = nn.Linear(d_in, H * hd), nn.Linear(d_in, H * hd), nn.Linear(d_in, H * hd)
        self.fq, self.fk = make_act(act, (H, hd), norm_dim=-1), make_act(act, (H, hd), norm_dim=-1)
        self.g = nn.Linear(d_in, H); nn.init.constant_(self.g.bias, 2.94)          # decay starts near 0.95
        self.o = nn.Linear(H * hd, d_out)
    def step(self, u, S):
        B = u.shape[0]; sh = lambda t: t.view(B, self.H, self.hd)
        q, k, v = self.fq(sh(self.q(u))), self.fk(sh(self.k(u))), sh(self.v(u))
        g = torch.sigmoid(self.g(u))[:, :, None, None]
        S = g * S + k[..., :, None] * v[..., None, :]
        return self.o(torch.einsum('bhi,bhij->bhj', q, S).reshape(B, -1)), S

class SeqNet(nn.Module):
    """two leaky AGRNU layers with linear attention (2 heads over the input, 1 over layer 1); op: main read-out,
    retro: separate retrodiction read-out (n_retro > 0), conf only to load attn_toy checkpoints"""
    def __init__(self, d_in, d, n_op, act, n_retro=0, with_conf=False, rho0=-2.2):
        super().__init__(); assert d % 2 == 0; self.d = d
        self.W1, self.U1, self.act1 = nn.Linear(d_in, d), nn.Linear(d, d, bias=False), make_act(act, (d,))
        self.W2, self.U2, self.act2 = nn.Linear(d, d), nn.Linear(d, d, bias=False), make_act(act, (d,))
        self.att1, self.att2 = Attn(d_in, 2, d // 2, d, act), Attn(d, 1, d, d, act)
        self.rho1, self.rho2 = nn.Parameter(torch.full((d,), rho0)), nn.Parameter(torch.full((d,), rho0))
        for U in (self.U1, self.U2): nn.init.uniform_(U.weight, -0.5 * (2 / d) ** 0.5, 0.5 * (2 / d) ** 0.5)
        self.op = nn.Linear(d, n_op)
        if with_conf: self.conf = nn.Linear(d, 1)
        self.retro = nn.Linear(d, n_retro) if n_retro else None
    def forward(self, x, noise=0.0, g=None):
        B, T, d = x.shape[0], x.shape[1], self.d
        h1, h2 = x.new_zeros(B, d), x.new_zeros(B, d)
        S1, S2 = x.new_zeros(B, 2, d // 2, d // 2), x.new_zeros(B, 1, d, d); H2 = []
        a1, a2 = torch.sigmoid(self.rho1), torch.sigmoid(self.rho2)
        for t in range(T):
            u = x[:, t]
            o1, S1 = self.att1.step(u, S1)
            h1 = (1 - a1) * h1 + a1 * self.act1(self.W1(u) + self.U1(h1) + o1)
            o2, S2 = self.att2.step(h1, S2)
            h2 = (1 - a2) * h2 + a2 * self.act2(self.W2(h1) + self.U2(h2) + o2)
            if noise:
                h1 = h1 + noise * torch.randn(h1.shape, generator=g, device=h1.device)
                h2 = h2 + noise * torch.randn(h2.shape, generator=g, device=h2.device)
            H2.append(h2)
        return torch.stack(H2, 1)

class ConvNet(nn.Module):
    """unnormalised CNN: conv c -> 2c (stride 2) -> 2c (stride 2), each followed by the activation, global mean pool, linear"""
    def __init__(self, c, act, n_cls=10):
        super().__init__()
        self.c1, self.a1 = nn.Conv2d(1, c, 3, padding=1), make_act(act, (c,), norm_dim=1, spatial=True)
        self.c2, self.a2 = nn.Conv2d(c, 2 * c, 3, stride=2, padding=1), make_act(act, (2 * c,), norm_dim=1, spatial=True)
        self.c3, self.a3 = nn.Conv2d(2 * c, 2 * c, 3, stride=2, padding=1), make_act(act, (2 * c,), norm_dim=1, spatial=True)
        self.fc = nn.Linear(2 * c, n_cls)
    def forward(self, x):
        return self.fc(self.a3(self.c3(self.a2(self.c2(self.a1(self.c1(x)))))).mean((2, 3)))

def agrnu_named(model): return [(n, m) for n, m in model.named_modules() if isinstance(m, AGRNU)]
def shape_params(model): return [p for _, m in agrnu_named(model) for p in m.parameters()]
def n_params(model): return sum(p.numel() for p in model.parameters())
