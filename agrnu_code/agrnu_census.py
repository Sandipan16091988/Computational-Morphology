"""agrnu_census.py: calibrated shape census for AGRNU units (15-16 Dec 2026).

A unit is described by its 7 AGRNU parameters and by samples of the inputs z it actually receives.
  1. Range: the curve is read over the 5-95 % range of those inputs (not a fixed [-4, 4] grid).
  2. Moved: mean |f - f_init| over that range; a unit at or below MOVED_THR is 'unchanged'.
  3. Shape: from turns of the curve that are at least DEPTH x its range (smaller wiggles ignored):
     rising, falling, V-rectifier (down then up), bump (up then down), wiggle (more turns), flat.
Report results at several MOVED_THR values (e.g. 0.05 / 0.1 / 0.2) and DEPTH values (0.05 / 0.10):
absolute 'unchanged' shares depend strongly on MOVED_THR.
"""
import numpy as np, torch, torch.nn.functional as F

MOVED_THR, DEPTH, PCT, NPTS = 0.1, 0.05, (5, 95), 401
NAMES = ('tau', 'p', 'gain', 'a', 'b', 'gamma', 'c_raw')
INIT = dict(tau=0., p=0., gain=1., a=1e-2, b=0., gamma=1., c_raw=5.)      # torch.full init in causeside_toy / attn_toy

def agrnu_curve(z, tau, p, gain, a, b, gamma, c_raw):
    """one channel's AGRNU transfer curve (stages 2-3; for stage-1 units pass z after the RMS norm)"""
    z = z * gamma; c = F.softplus(c_raw); zc = c * torch.tanh(z / c)
    return torch.tanh((z - F.softplus(tau)) * F.softplus(p)) * torch.sigmoid(z) * gain + torch.tanh(a * z + b) * zc

def zigzag(y, depth=DEPTH):
    rng = y.max() - y.min()
    if rng < 1e-3: return 'flat'
    h = depth * rng; lo = hi = y[0]; d = 0; ext = y[0]; turns = []
    for v in y[1:]:
        if d == 0:
            lo, hi = min(lo, v), max(hi, v)
            if hi - v >= h: d, ext = -1, v; turns.append(-1)
            elif v - lo >= h: d, ext = 1, v; turns.append(1)
        elif d == 1:
            if v > ext: ext = v
            elif ext - v >= h: d, ext = -1, v; turns.append(-1)
        else:
            if v < ext: ext = v
            elif v - ext >= h: d, ext = 1, v; turns.append(1)
    return {(1,): 'rising', (-1,): 'falling', (-1, 1): 'V-rectifier', (1, -1): 'bump'}.get(tuple(turns), 'wiggle')

def classify(params, z_samples, moved_thr=MOVED_THR, depth=DEPTH, init=INIT):
    """params: dict of the 7 scalar parameters; z_samples: 1-D array of inputs the unit received"""
    lo, hi = np.percentile(np.asarray(z_samples), PCT); z = torch.linspace(float(lo), float(hi), NPTS)
    with torch.no_grad():
        y = agrnu_curve(z, **{k: torch.as_tensor(params[k], dtype=torch.float32) for k in NAMES}).numpy()
        y0 = agrnu_curve(z, **{k: torch.tensor(init[k]) for k in NAMES}).numpy()
    moved = float(np.abs(y - y0).mean())
    return dict(used_lo=float(lo), used_hi=float(hi), moved=moved, shape='unchanged' if moved <= moved_thr else zigzag(y, depth),
                shape_any=zigzag(y, depth))      # shape_any: shape ignoring the moved test

def census_attn_toy(m, A, n=500, seed=7):
    """every AGRNU unit of attn_toy.AttnNet: post-layer neurons and attention q/k feature-map channels"""
    Z = A.unit_inputs(m, n=n, seed=seed); rows = []
    for L, act in ((1, m.act1), (2, m.act2)):
        for j in range(m.d):
            r = classify({k: getattr(act, k)[j].detach() for k in NAMES}, Z[f'post {L}'][:, j].numpy())
            rows.append(dict(group=f'post-layer L{L}', head=0, unit=j, **r))
    for L, at in ((1, m.att1), (2, m.att2)):
        for which, fm in (('q', at.fq), ('k', at.fk)):
            for h in range(at.H):
                for j in range(at.hd):
                    r = classify({k: getattr(fm, k)[h, j].detach() for k in NAMES}, Z[f'{which} {L}'][:, h, j].numpy())
                    rows.append(dict(group=f'attention q/k L{L}', head=h + 1, unit=j, kind=which, **r))
    return rows
