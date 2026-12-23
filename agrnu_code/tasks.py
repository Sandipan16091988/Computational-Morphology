"""tasks.py: the tasks of the morphology grid, their losses, evaluations and census inputs.

Grid tasks (v6, 17 Dec 2026), all on the same SeqNet so that modality is the only thing that changes:
fourwave      cross-modal: a past wave (delta/square/bell/sine, size 0.5-2) on channel 0 at t=5, a probe wave on channel 1 at
              t=40, 60 steps. landscape = present + future; cause: + 0.7 x retrodiction of the past wave on the last K states.
              v6: with cfg['fw_fit'] = 'xfit_l1' the training future term is a held-out R^2 within the batch (ridge lam 1,
              fit on one half, scored on the other): the in-batch R^2 reaches 1.000 on random features once width + 1 >= batch.
charlm        language: Tiny Shakespeare, next character; cause: + 0.7 x name the character at t-4 from the state at t
fsdd_digit    audio: Free Spoken Digit Dataset v1.0.10, 40-band log-mel, 80 frames; spoken digit (10 classes)
fsdd_speaker  audio, second task on the same clips: who is speaking (6 speakers)
lorenz        physics: Lorenz-63 with per-episode sigma, rho, beta (+-20 %), 64 noisy observed states; predict the next state
mnist_rows    vision: MNIST as 28 rows; digit from the last state
cause for fsdd_*, lorenz, mnist_rows: + 0.7 x recover the input 4 steps back from the state at t, as charlm does.
Not in the v6 grid: procedure (report part 2, 13.1) and mnist on the unnormalised CNN; their code stays for the earlier runs.
In 'trad' runs the retrodiction read-out still trains, on detached states, so it cannot shape the network; every arm is scored
the same way. Sequence tasks train under neuron noise (cfg['train_noise']) in both arms.
"""
import math, os, json, hashlib, string, urllib.request
import numpy as np, torch, torch.nn.functional as F
from agrnu_core import SeqNet, ConvNet, AGRNU, SHAPE_NAMES, agrnu_named

def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()

def _solve(A, B):
    """torch.linalg.solve; only if it fails: pseudo-inverse, or NaN when the inputs are not finite (a diverged run)"""
    try: return torch.linalg.solve(A, B)
    except RuntimeError:
        if not (torch.isfinite(A).all() and torch.isfinite(B).all()): return torch.full_like(B, float('nan'))
        return torch.linalg.pinv(A) @ B

def ridge(X, Y, lam=1e-3):
    X = torch.cat([X, torch.ones_like(X[:, :1])], 1)
    return _solve(X.T @ X + lam * torch.eye(X.shape[1], device=X.device), X.T @ Y)
def apply_ridge(w, X): return torch.cat([X, torch.ones_like(X[:, :1])], 1) @ w

class Task:
    name, seq, losses, primary = '', True, ('cause', 'trad'), ''
    GROUPS = {'act1': 'post-layer L1', 'act2': 'post-layer L2', 'att1.fq': 'attention q L1', 'att1.fk': 'attention k L1',
              'att2.fq': 'attention q L2', 'att2.fk': 'attention k L2', 'a1': 'conv L1', 'a2': 'conv L2', 'a3': 'conv L3'}
    def width_candidates(self): return range(4, 241, 2)
    def units(self, m, dev, max_samples=40000):
        """(group, head, unit, params, z_samples) for every AGRNU unit; z = the unit's input before gamma on a fixed batch"""
        named = agrnu_named(m)
        if not named: return []
        for _, a in named: a.capture, a._cap = True, []
        was = m.training; m.eval()
        try:
            with torch.no_grad(): self.census_forward(m, dev)
        finally:
            m.train(was)
        out, rng = [], np.random.default_rng(0)
        for name, a in named:
            z = torch.cat(a._cap, 0); a.capture, a._cap = False, []
            if a.spatial: z = z.transpose(0, 1).reshape(z.shape[1], -1)
            elif z.dim() == 2: z = z.T
            else: z = z.permute(1, 2, 0).reshape(-1, z.shape[0])
            P = {k: getattr(a, k).detach().reshape(-1).cpu() for k in SHAPE_NAMES}
            hd = a.gamma.shape[-1] if a.gamma.dim() == 2 else None
            zc = z.cpu().numpy()
            for i in range(zc.shape[0]):
                zi = zc[i] if zc.shape[1] <= max_samples else rng.choice(zc[i], max_samples, replace=False)
                head, unit = (i // hd + 1, i % hd) if hd else (0, i)
                out.append((self.GROUPS[name], head, unit, {k: float(P[k][i]) for k in SHAPE_NAMES}, zi))
        return out

# ---------------------------------------------------------------- four-wave
T_FW, TP, TF, EPS, VAR = 60, 5, 40, 0.05, 1.5 ** 2 / 12
KINDS = ('delta', 'square', 'bell', 'sine')

def _wave(kind, A, t0):
    n = A.shape[0]; x = torch.zeros(n, T_FW); t = torch.arange(T_FW, dtype=torch.float32)
    if kind == 'delta': x[:, t0] = A
    elif kind == 'square': x[:, t0:t0 + 4] = A[:, None]; x[:, t0 + 4:t0 + 8] = -A[:, None]
    elif kind == 'bell': x = A[:, None] * torch.exp(-(t - (t0 + 4)) ** 2 / (2 * 1.5 ** 2))
    elif kind == 'sine': x[:, t0:t0 + 16] = A[:, None] * torch.sin(2 * math.pi * torch.arange(16) / 8)
    return x

def fw_episodes(n, g, dev):
    """the same draws as causeside_toy.episodes (CPU generator), moved to dev"""
    A = 0.5 + 1.5 * torch.rand(n, generator=g); Bv = 0.5 + 1.5 * torch.rand(n, generator=g)
    kp = torch.randint(0, 4, (n,), generator=g); kf = torch.randint(0, 4, (n,), generator=g)
    x = torch.zeros(n, T_FW, 2)
    for i, k in enumerate(KINDS):
        x[:, :, 0] += (kp == i).float()[:, None] * _wave(k, A, TP); x[:, :, 1] += (kf == i).float()[:, None] * _wave(k, Bv, TF)
    return x.to(dev), A.to(dev), Bv.to(dev), kp.to(dev)

def r2(feat, y, lam=1e-3):
    X = torch.cat([feat, torch.ones_like(feat[:, :1])], 1)
    w = _solve(X.T @ X + lam * torch.eye(X.shape[1], device=X.device), X.T @ y)
    return (1 - ((y - X @ w) ** 2).sum() / ((y - y.mean()) ** 2).sum()).clamp(0, 1)

def r2_xfit(feat, y, lam=1e-3, soft=10.0):
    """held-out R^2 within a batch: fit the ridge on one half, score it on the other, both ways, averaged. Honest at any width
    (random features score about 0), unlike r2(), which reaches 1.000 once width + 1 >= batch. Floored smoothly at 0,
    softplus(soft * R^2) / soft (0.07 at R^2 = 0, 1.00 at 1), so the term keeps a gradient while held-out R^2 is still <= 0"""
    h = feat.shape[0] // 2; out = []
    for fi, si in ((slice(0, h), slice(h, 2 * h)), (slice(h, 2 * h), slice(0, h))):
        Xf = torch.cat([feat[fi], torch.ones_like(feat[fi][:, :1])], 1); Xs = torch.cat([feat[si], torch.ones_like(feat[si][:, :1])], 1)
        if Xf.shape[1] > Xf.shape[0]:                     # more features than samples: the kernel form is better conditioned
            w = Xf.T @ _solve(Xf @ Xf.T + lam * torch.eye(Xf.shape[0], device=feat.device), y[fi])
        else:
            w = _solve(Xf.T @ Xf + lam * torch.eye(Xf.shape[1], device=feat.device), Xf.T @ y[fi])
        ys = y[si]; out.append(1 - ((ys - Xs @ w) ** 2).sum() / ((ys - ys.mean()) ** 2).sum())
    r = (out[0] + out[1]) / 2
    return F.softplus(soft * r) / soft if soft else r.clamp(0, 1)

XFIT_LAM = {'xfit': 1e-3, 'xfit_l1': 1.0}

def fw_landscape(H2, A, Bv, fit='insample'):
    """(past, present, future) terms. fit 'xfit_l1' (v6.1, the grid's): past and future as held-out R^2 within the batch with
    ridge lam 1. 'xfit' (lam 1e-3) stalls at widths 22 and 32 (future R^2 about 0.03 at 5K and 10K) but trains at 74;
    lam 1 trains at all three (0.970, 0.978, 0.984 at 375 steps)"""
    hT = H2[:, -1]; rms = H2.pow(2).mean(-1).sqrt()
    f = (lambda X, y: r2_xfit(X, y, lam=XFIT_LAM[fit])) if fit in XFIT_LAM else r2
    return f(hT, A), torch.exp(-((rms - 0.5) / 0.3) ** 2).mean(), f(hT, Bv)

class FourWave(Task):
    name, primary = 'fourwave', 'future_n05'
    def load(self, data_dir, fake=False): return dict(fourwave='synthetic (generated on the fly)')
    def model(self, width, act): return SeqNet(2, width, 5, act, with_conf=True)
    def train_loss(self, m, g, gn, cfg, dev):
        x, A, Bv, kp = fw_episodes(cfg['batch'], g, dev)
        H2 = m(x, noise=cfg['train_noise'], g=gn); _, pr, f = fw_landscape(H2, A, Bv, cfg.get('fw_fit', 'insample'))
        land = -(torch.log(EPS + pr) + torch.log(EPS + f)) / 2
        K = cfg['retro_K']; Hw = H2[:, T_FW - K:]; use = cfg['loss'] == 'cause'
        out = m.op(Hw if use else Hw.detach())
        lo = F.cross_entropy(out[..., :4].reshape(-1, 4), kp.repeat_interleave(K)) + ((out[..., 4] - A[:, None]) ** 2).mean() / VAR
        return land + (0.7 * lo if use else lo), dict(landscape=land, retro=lo)
    def evaluate(self, m, cfg, dev, n=2000):
        out, curves = {}, {}
        with torch.no_grad():
            for tag, nz in (('clean', 0.0), ('n05', 0.05), ('n10', 0.1)):
                sets = []
                for s in (999 + cfg['seed'], 1999 + cfg['seed']):
                    x, A, Bv, kp = fw_episodes(n, torch.Generator().manual_seed(s), dev)
                    H = m(x, noise=nz, g=torch.Generator(device=dev).manual_seed(s + 7)) if nz else m(x)
                    sets.append((H, A, Bv, kp))
                (H1, A1, _, k1), (H2, A2, B2, k2) = sets; tp, sr, ro = [], [], []
                for t in range(40, 60):
                    wt = ridge(H1[:, t], F.one_hot(k1, 4).float()); tp.append((apply_ridge(wt, H2[:, t]).argmax(1) == k2).float().mean().item())
                    ws = ridge(H1[:, t], A1[:, None]); pred = apply_ridge(ws, H2[:, t])[:, 0]
                    sr.append((1 - ((A2 - pred) ** 2).sum() / ((A2 - A2.mean()) ** 2).sum()).item())
                    ro.append((m.op(H2[:, t])[:, :4].argmax(1) == k2).float().mean().item())
                _, pr, f = fw_landscape(H2, A2, B2)
                out.update({f'type59_{tag}': tp[-1], f'size59_{tag}': sr[-1], f'readout_min_{tag}': min(ro),
                            f'future_{tag}': f.item(), f'present_{tag}': pr.item()})
                curves[tag] = dict(type_probe=tp, size_r2_probe=sr, type_readout=ro)
        out['curves_t40_59'] = curves
        return out
    def census_forward(self, m, dev):
        m(fw_episodes(500, torch.Generator().manual_seed(7), dev)[0])

# ---------------------------------------------------------------- procedure
COMPS = [(i, j) for i in range(6) for j in range(6) if i != j]                      # 30 ordered compositions
_perm = torch.randperm(30, generator=torch.Generator().manual_seed(1234)).tolist()
TRAIN_COMPS, HELD_COMPS = [COMPS[i] for i in _perm[:20]], [COMPS[i] for i in _perm[20:]]
PRIMS, K_SUP, D_PROC = ('add1', 'add3', 'mul2', 'reverse', 'roll', 'swap01'), 4, 82

def prim(s, k):
    if k == 0: return (s + 1) % 10
    if k == 1: return (s + 3) % 10
    if k == 2: return (2 * s) % 10
    if k == 3: return s.flip(-1)
    if k == 4: return s.roll(1, dims=-1)
    return s[..., [1, 0, 2, 3]]

def proc_episodes(n, g, comps, dev):
    """steps 0..3: support (before, after); step 4: query before + flag; step 5: a support pair's before + retro flag"""
    ci = torch.randint(0, len(comps), (n,), generator=g)
    st = torch.randint(0, 10, (n, K_SUP + 1, 4), generator=g); out = torch.empty_like(st)
    for idx, (i, j) in enumerate(comps):
        sel = ci == idx
        if sel.any(): out[sel] = prim(prim(st[sel], i), j)
    rj = torch.randint(0, K_SUP, (n,), generator=g); ar = torch.arange(n)
    oh = lambda s: F.one_hot(s, 10).float().flatten(-2)
    x = torch.zeros(n, K_SUP + 2, D_PROC)
    x[:, :K_SUP, :40], x[:, :K_SUP, 40:80] = oh(st[:, :K_SUP]), oh(out[:, :K_SUP])
    x[:, K_SUP, :40], x[:, K_SUP, 80] = oh(st[:, K_SUP]), 1.
    x[:, K_SUP + 1, :40], x[:, K_SUP + 1, 81] = oh(st[ar, rj]), 1.
    return x.to(dev), out[:, K_SUP].to(dev), out[ar, rj].to(dev)

class Procedure(Task):
    name, primary = 'procedure', 'seen_acc_clean'
    def load(self, data_dir, fake=False):
        return dict(procedure=dict(primitives=PRIMS, train_compositions=TRAIN_COMPS, held_out_compositions=HELD_COMPS, support_pairs=K_SUP))
    def model(self, width, act): return SeqNet(D_PROC, width, 40, act, n_retro=40)
    def train_loss(self, m, g, gn, cfg, dev):
        x, yq, yr = proc_episodes(cfg['batch'], g, TRAIN_COMPS, dev)
        H = m(x, noise=cfg['train_noise'], g=gn); use = cfg['loss'] == 'cause'
        main = F.cross_entropy(m.op(H[:, K_SUP]).view(-1, 10), yq.reshape(-1))
        hr = H[:, K_SUP + 1]; lo = F.cross_entropy(m.retro(hr if use else hr.detach()).view(-1, 10), yr.reshape(-1))
        return main + (0.7 * lo if use else lo), dict(main=main, retro=lo)
    def evaluate(self, m, cfg, dev, n=2000):
        out = {}
        with torch.no_grad():
            for tag, nz in (('clean', 0.0), ('n05', 0.05)):
                for split, comps, s in (('seen', TRAIN_COMPS, 991), ('unseen', HELD_COMPS, 992)):
                    x, yq, yr = proc_episodes(n, torch.Generator().manual_seed(s * 1000 + cfg['seed']), comps, dev)
                    H = m(x, noise=nz, g=torch.Generator(device=dev).manual_seed(s + 7)) if nz else m(x)
                    out[f'{split}_acc_{tag}'] = (m.op(H[:, K_SUP]).view(-1, 4, 10).argmax(-1) == yq).all(1).float().mean().item()
                    out[f'{split}_retro_acc_{tag}'] = (m.retro(H[:, K_SUP + 1]).view(-1, 4, 10).argmax(-1) == yr).all(1).float().mean().item()
        return out
    def census_forward(self, m, dev):
        m(proc_episodes(500, torch.Generator().manual_seed(7), TRAIN_COMPS, dev)[0])

# ---------------------------------------------------------------- character LM
TS_URL = 'https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt'

class CharLM(Task):
    name, primary, L, BACK = 'charlm', 'neg_val_bpc_clean', 64, 4
    def load(self, data_dir, fake=False):
        path = os.path.join(data_dir, 'tinyshakespeare.txt')
        if fake:
            al = string.ascii_letters + ' .,;:!?\n'; r = np.random.default_rng(0)
            text = ''.join(r.choice(list(al), 200000)); info = 'FAKE text for smoke tests'
        else:
            if not os.path.exists(path): urllib.request.urlretrieve(TS_URL, path)
            text = open(path, encoding='utf-8').read(); info = dict(url=TS_URL, file='tinyshakespeare.txt', sha256=sha256(path), chars=len(text))
        self.chars = sorted(set(text)); self.V = len(self.chars); idx = {c: i for i, c in enumerate(self.chars)}
        ids = torch.tensor([idx[c] for c in text], dtype=torch.long); n = int(0.9 * len(ids))
        self.train_ids, self.val_ids = ids[:n], ids[n:]
        return dict(charlm=dict(source=info, vocab=self.V, split='first 90% train / last 10% validation'))
    def to(self, dev): self.tr_dev, self.va_dev = self.train_ids.to(dev), self.val_ids.to(dev); return self
    def model(self, width, act): return SeqNet(self.V, width, self.V, act, n_retro=self.V)
    def _windows(self, ids, n, g, dev):
        st = torch.randint(0, len(ids) - self.L - 1, (n,), generator=g).to(dev)
        return ids[st[:, None] + torch.arange(self.L + 1, device=dev)]
    def train_loss(self, m, g, gn, cfg, dev):
        w = self._windows(self.tr_dev, cfg['batch'], g, dev); x = F.one_hot(w[:, :-1], self.V).float()
        H = m(x, noise=cfg['train_noise'], g=gn); use = cfg['loss'] == 'cause'
        main = F.cross_entropy(m.op(H).reshape(-1, self.V), w[:, 1:].reshape(-1))
        hr = H[:, self.BACK:]; lo = F.cross_entropy(m.retro(hr if use else hr.detach()).reshape(-1, self.V), w[:, :self.L - self.BACK].reshape(-1))
        return main + (0.7 * lo if use else lo), dict(main=main, retro=lo)
    def evaluate(self, m, cfg, dev, n=256):
        out = {}
        with torch.no_grad():
            w = self._windows(self.va_dev, n, torch.Generator().manual_seed(4242), dev); x = F.one_hot(w[:, :-1], self.V).float()
            for tag, nz in (('clean', 0.0), ('n05', 0.05)):
                H = m(x, noise=nz, g=torch.Generator(device=dev).manual_seed(4249)) if nz else m(x)
                bpc = F.cross_entropy(m.op(H).reshape(-1, self.V), w[:, 1:].reshape(-1)).item() / math.log(2)
                out[f'val_bpc_{tag}'], out[f'neg_val_bpc_{tag}'] = bpc, -bpc
                out[f'retro_acc_{tag}'] = (m.retro(H[:, self.BACK:]).argmax(-1) == w[:, :self.L - self.BACK]).float().mean().item()
        return out
    def census_forward(self, m, dev):
        w = self._windows(self.va_dev, 64, torch.Generator().manual_seed(7), dev); m(F.one_hot(w[:, :-1], self.V).float())

# ---------------------------------------------------------------- MNIST
class MNIST(Task):
    name, seq, losses, primary = 'mnist', False, ('ce',), 'test_acc'
    def width_candidates(self): return range(2, 81)
    def load(self, data_dir, fake=False):
        if fake:
            g = torch.Generator().manual_seed(0)
            self.Xtr, self.ytr = torch.randn(4096, 1, 28, 28, generator=g), torch.randint(0, 10, (4096,), generator=g)
            self.Xte, self.yte = torch.randn(1024, 1, 28, 28, generator=g), torch.randint(0, 10, (1024,), generator=g)
            return dict(mnist='FAKE data for smoke tests')
        from torchvision import datasets
        tr, te = datasets.MNIST(data_dir, train=True, download=True), datasets.MNIST(data_dir, train=False, download=True)
        f = lambda d: ((d.data.float() / 255 - 0.1307) / 0.3081)[:, None]
        self.Xtr, self.ytr, self.Xte, self.yte = f(tr), tr.targets, f(te), te.targets
        raw = os.path.join(data_dir, 'MNIST', 'raw')
        return dict(mnist=dict(source='torchvision.datasets.MNIST', files={fn: sha256(os.path.join(raw, fn)) for fn in sorted(os.listdir(raw))},
                               train=len(self.ytr), test=len(self.yte), normalisation='(x/255 - 0.1307) / 0.3081'))
    def to(self, dev): self.Xtr_d, self.ytr_d, self.Xte_d, self.yte_d = self.Xtr.to(dev), self.ytr.to(dev), self.Xte.to(dev), self.yte.to(dev); return self
    def model(self, width, act): return ConvNet(width, act)
    def train_loss(self, m, g, gn, cfg, dev):
        i = torch.randint(0, len(self.ytr), (cfg['batch'],), generator=g).to(dev)
        loss = F.cross_entropy(m(self.Xtr_d[i]), self.ytr_d[i]); return loss, dict(main=loss)
    def evaluate(self, m, cfg, dev):
        with torch.no_grad():
            correct = sum((m(self.Xte_d[i:i + 1000]).argmax(1) == self.yte_d[i:i + 1000]).sum().item() for i in range(0, len(self.yte), 1000))
        return dict(test_acc=correct / len(self.yte))
    def census_forward(self, m, dev): m(self.Xte_d[:256])

# ---------------------------------------------------------------- shared by the v6 sequence tasks
def _seq_loss(m, x, y_main, main_fn, cfg, back=4):
    """main loss + retrodiction of the input `back` steps earlier (cause: 0.7 x, through the network; trad: detached)"""
    H = m(x, noise=cfg['train_noise'], g=cfg['_gn']); use = cfg['loss'] == 'cause'
    main = main_fn(m, H, y_main); hr = H[:, back:]
    lo = F.mse_loss(m.retro(hr if use else hr.detach()), x[:, :x.shape[1] - back])
    return main + (0.7 * lo if use else lo), dict(main=main, retro=lo)

def _retro_r2(m, H, x, back=4):
    pred = m.retro(H[:, back:]); tgt = x[:, :x.shape[1] - back]
    return (1 - ((pred - tgt) ** 2).sum() / ((tgt - tgt.mean((0, 1))) ** 2).sum()).item()

NOISES = (('clean', 0.0), ('n05', 0.05), ('n10', 0.1))

# ---------------------------------------------------------------- spoken digits (audio)
FSDD_TAG = 'v1.0.10'
FSDD_URL = 'https://github.com/Jakobovski/free-spoken-digit-dataset/archive/refs/tags/v1.0.10.zip'
FSDD_SHA = '45a9b976ba3397a2fd5c70a9f2e43c34f442a3a6be47392ecfc41174b678f37e'   # sorted file names + bytes of the 3,000 wavs
SR, WIN, HOP, NFFT, NMEL, T_FS, FLOOR = 8000, 200, 80, 512, 40, 80, 1e-3
N_FS = NFFT + (T_FS - 1) * HOP                                   # 6,832 samples (0.854 s) give exactly 80 frames
_FSDD = {}

def mel_filterbank(n_mel=NMEL, n_fft=NFFT, sr=SR):
    """triangular mel filters with continuous weights on the FFT bin frequencies (no empty low bands)"""
    hz2mel = lambda f: 2595 * np.log10(1 + f / 700); mel2hz = lambda m: 700 * (10 ** (m / 2595) - 1)
    edges = mel2hz(np.linspace(hz2mel(0), hz2mel(sr / 2), n_mel + 2)); f = np.linspace(0, sr / 2, n_fft // 2 + 1)
    lo, c, hi = edges[:-2, None], edges[1:-1, None], edges[2:, None]
    return torch.tensor(np.maximum(0, np.minimum((f - lo) / (c - lo), (hi - f) / (hi - c))), dtype=torch.float32)

def fsdd_data(data_dir, fake=False):
    """(X: clips x 80 frames x 40 log-mel bands, standardised per band on the training frames; digit; speaker; recording index; info)"""
    key = (data_dir, fake)
    if key in _FSDD: return _FSDD[key]
    if fake:
        g = torch.Generator().manual_seed(0); n = 600
        out = (torch.randn(n, T_FS, NMEL, generator=g), torch.randint(0, 10, (n,), generator=g), torch.randint(0, 6, (n,), generator=g),
               torch.randint(0, 50, (n,), generator=g), 'FAKE features for smoke tests', 6)
        _FSDD[key] = out; return out
    import wave, zipfile
    rec = os.path.join(data_dir, 'fsdd', 'recordings')
    if not os.path.isdir(rec) or len([f for f in os.listdir(rec) if f.endswith('.wav')]) < 3000:
        zp = os.path.join(data_dir, f'fsdd_{FSDD_TAG}.zip'); urllib.request.urlretrieve(FSDD_URL, zp); os.makedirs(rec, exist_ok=True)
        with zipfile.ZipFile(zp) as z:
            for n in z.namelist():
                if '/recordings/' in n and n.endswith('.wav'): open(os.path.join(rec, os.path.basename(n)), 'wb').write(z.read(n))
    files = sorted(f for f in os.listdir(rec) if f.endswith('.wav')); h = hashlib.sha256()
    for f in files: h.update(f.encode()); h.update(open(os.path.join(rec, f), 'rb').read())
    if h.hexdigest() != FSDD_SHA: raise RuntimeError(f'FSDD recordings in {rec} are not those of {FSDD_TAG} (sha256 differs)')
    speakers = sorted({f.split('_')[1] for f in files}); fb, win = mel_filterbank(), torch.hann_window(WIN)
    X, dg, sp, ix, nreal = [], [], [], [], []
    for f in files:
        with wave.open(os.path.join(rec, f)) as w: a = np.frombuffer(w.readframes(w.getnframes()), dtype='<i2').astype(np.float32) / 32768
        nreal.append(min(T_FS, max(1, 1 + (len(a) - NFFT) // HOP)))
        a = torch.tensor(np.pad(a[:N_FS], (0, max(0, N_FS - len(a)))))                       # silence after the word, or cut at 0.854 s
        S = torch.stft(a, NFFT, hop_length=HOP, win_length=WIN, window=win, center=False, return_complex=True).abs() ** 2
        X.append(torch.log(fb @ S + FLOOR).T); d, s, i = f[:-4].split('_'); dg.append(int(d)); sp.append(speakers.index(s)); ix.append(int(i))
    X, dg, sp, ix = torch.stack(X), torch.tensor(dg), torch.tensor(sp), torch.tensor(ix)
    tr = ix >= 5; real = torch.arange(T_FS)[None, :] < torch.tensor(nreal)[:, None]           # statistics from real training frames
    fr = X[tr][real[tr]]; X = (X - fr.mean(0)) / (fr.std(0) + 1e-6)
    info = dict(source=FSDD_URL, tag=FSDD_TAG, recordings_sha256=FSDD_SHA, clips=len(files), speakers=speakers, license='CC BY-SA 4.0',
                split='recordings 0-4 of each speaker and digit = test (the official split), 5-49 = train',
                features=f'{NMEL}-band log-mel (log(E + {FLOOR})), {WIN / SR * 1000:.0f} ms Hann window, {HOP / SR * 1000:.0f} ms hop, '
                         f'n_fft {NFFT}, {T_FS} frames (0.854 s; longer clips cut, shorter padded with silence), standardised per band',
                clips_cut=int((torch.tensor(nreal) >= T_FS).sum()))
    out = (X, dg, sp, ix, info, len(speakers)); _FSDD[key] = out; return out

class FSDD(Task):
    """spoken digit (label 'digit', 10 classes) or speaker identity (label 'speaker'), read from the last state"""
    BACK = 4
    def __init__(self, label): self.label, self.name, self.primary = label, f'fsdd_{label}', 'test_acc_clean'
    def load(self, data_dir, fake=False):
        X, dg, sp, ix, info, n_spk = fsdd_data(data_dir, fake); y = dg if self.label == 'digit' else sp
        self.n_cls = 10 if self.label == 'digit' else n_spk; tr = ix >= 5
        self.Xtr, self.ytr, self.Xte, self.yte = X[tr], y[tr], X[~tr], y[~tr]
        return {'fsdd': info}
    def to(self, dev): self.Xtr_d, self.ytr_d, self.Xte_d, self.yte_d = self.Xtr.to(dev), self.ytr.to(dev), self.Xte.to(dev), self.yte.to(dev); return self
    def model(self, width, act): return SeqNet(NMEL, width, self.n_cls, act, n_retro=NMEL)
    def train_loss(self, m, g, gn, cfg, dev):
        i = torch.randint(0, len(self.ytr), (cfg['batch'],), generator=g).to(dev)
        return _seq_loss(m, self.Xtr_d[i], self.ytr_d[i], lambda m, H, y: F.cross_entropy(m.op(H[:, -1]), y), {**cfg, '_gn': gn}, self.BACK)
    def evaluate(self, m, cfg, dev):
        out = {}
        with torch.no_grad():
            for tag, nz in NOISES:
                H = m(self.Xte_d, noise=nz, g=torch.Generator(device=dev).manual_seed(4249)) if nz else m(self.Xte_d)
                out[f'test_acc_{tag}'] = (m.op(H[:, -1]).argmax(1) == self.yte_d).float().mean().item()
                if tag != 'n10': out[f'retro_r2_{tag}'] = _retro_r2(m, H, self.Xte_d, self.BACK)
        return out
    def census_forward(self, m, dev): m(self.Xte_d[:256])

# ---------------------------------------------------------------- Lorenz-63 (physics)
LZ_T, LZ_DT, LZ_SUB, LZ_BURN, LZ_OBS = 64, 0.01, 10, 300, 0.05     # 64 observed states, 0.1 time units apart, after 3 units
LZ_SHIFT, LZ_SCALE = torch.tensor([0., 0., 25.]), 10.0             # observed as (x, y, z - 25) / 10

def lorenz_bank(n, seed):
    """n episodes, each with its own sigma, rho, beta (+-20 % around 10, 28, 8/3); RK4 at dt 0.01.
    returns noisy observations (n, 65, 3), clean states (n, 65, 3), parameters (n, 3)"""
    g = torch.Generator().manual_seed(seed); u = lambda: 0.8 + 0.4 * torch.rand(n, generator=g)
    sig, rho, beta = 10 * u(), 28 * u(), 8 / 3 * u()
    s = torch.randn(n, 3, generator=g) * 5 + LZ_SHIFT
    def f(s):
        x, y, z = s.unbind(1); return torch.stack([sig * (y - x), x * (rho - z) - y, x * y - beta * z], 1)
    def rk4(s):
        k1 = f(s); k2 = f(s + 0.5 * LZ_DT * k1); k3 = f(s + 0.5 * LZ_DT * k2); k4 = f(s + LZ_DT * k3)
        return s + LZ_DT / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    for _ in range(LZ_BURN): s = rk4(s)
    traj = []
    for _ in range(LZ_T + 1):
        traj.append(s)
        for _ in range(LZ_SUB): s = rk4(s)
    traj = (torch.stack(traj, 1) - LZ_SHIFT) / LZ_SCALE
    return traj + LZ_OBS * torch.randn(traj.shape, generator=g), traj, torch.stack([sig, rho, beta], 1)

class Lorenz(Task):
    """from the noisy observations up to t, predict the clean state at t+1 (all t); cause: recover the clean state at t-4"""
    name, primary, BACK = 'lorenz', 'next_r2_clean', 4
    def load(self, data_dir, fake=False):
        n_tr, n_te = (2000, 500) if fake else (50_000, 2_000)
        self.Otr, self.Ctr, _ = lorenz_bank(n_tr, 11); self.Ote, self.Cte, _ = lorenz_bank(n_te, 12)
        return {'lorenz': dict(source='synthetic Lorenz-63, generated at load', train_episodes=n_tr, test_episodes=n_te,
                               parameters='sigma, rho, beta each drawn per episode within +-20 % of (10, 28, 8/3)',
                               integration=f'RK4, dt {LZ_DT}, {LZ_BURN} burn-in steps, observed every {LZ_SUB} steps, {LZ_T + 1} states',
                               observation=f'(x, y, z - 25) / 10 + N(0, {LZ_OBS}^2)', seeds='train 11, test 12')}
    def to(self, dev): self.Otr_d, self.Ctr_d, self.Ote_d, self.Cte_d = self.Otr.to(dev), self.Ctr.to(dev), self.Ote.to(dev), self.Cte.to(dev); return self
    def model(self, width, act): return SeqNet(3, width, 3, act, n_retro=3)
    def _r2(self, pred, tgt):
        return (1 - ((pred - tgt) ** 2).sum((0, 1)) / ((tgt - tgt.mean((0, 1))) ** 2).sum((0, 1))).mean().item()
    def train_loss(self, m, g, gn, cfg, dev):
        i = torch.randint(0, len(self.Otr), (cfg['batch'],), generator=g).to(dev); x = self.Otr_d[i, :LZ_T]; c = self.Ctr_d[i]
        H = m(x, noise=cfg['train_noise'], g=gn); use = cfg['loss'] == 'cause'
        main = F.mse_loss(m.op(H), c[:, 1:]); hr = H[:, self.BACK:]
        lo = F.mse_loss(m.retro(hr if use else hr.detach()), c[:, :LZ_T - self.BACK])
        return main + (0.7 * lo if use else lo), dict(main=main, retro=lo)
    def evaluate(self, m, cfg, dev):
        out = {}; x, c = self.Ote_d[:, :LZ_T], self.Cte_d
        with torch.no_grad():
            for tag, nz in NOISES:
                H = m(x, noise=nz, g=torch.Generator(device=dev).manual_seed(4249)) if nz else m(x)
                out[f'next_r2_{tag}'] = self._r2(m.op(H)[:, self.BACK:], c[:, 1 + self.BACK:])        # from t = 4 on
                if tag != 'n10': out[f'retro_r2_{tag}'] = self._r2(m.retro(H[:, self.BACK:]), c[:, :LZ_T - self.BACK])
            out['persistence_r2'] = self._r2(x[:, self.BACK:], c[:, 1 + self.BACK:])               # baseline: next = current
        return out
    def census_forward(self, m, dev): m(self.Ote_d[:256, :LZ_T])

# ---------------------------------------------------------------- MNIST as 28 rows (vision on the same SeqNet)
class MNISTRows(MNIST):
    name, seq, losses, primary, BACK = 'mnist_rows', True, ('cause', 'trad'), 'test_acc_clean', 4
    def width_candidates(self): return Task.width_candidates(self)
    def to(self, dev):
        super().to(dev); self.Rtr_d, self.Rte_d = self.Xtr_d[:, 0], self.Xte_d[:, 0]; return self
    def model(self, width, act): return SeqNet(28, width, 10, act, n_retro=28)
    def train_loss(self, m, g, gn, cfg, dev):
        i = torch.randint(0, len(self.ytr), (cfg['batch'],), generator=g).to(dev)
        return _seq_loss(m, self.Rtr_d[i], self.ytr_d[i], lambda m, H, y: F.cross_entropy(m.op(H[:, -1]), y), {**cfg, '_gn': gn}, self.BACK)
    def evaluate(self, m, cfg, dev):
        out = {}
        with torch.no_grad():
            for tag, nz in NOISES:
                g = torch.Generator(device=dev).manual_seed(4249); ok = 0
                for i in range(0, len(self.yte), 1000):
                    x = self.Rte_d[i:i + 1000]; H = m(x, noise=nz, g=g) if nz else m(x)
                    ok += (m.op(H[:, -1]).argmax(1) == self.yte_d[i:i + 1000]).sum().item()
                    if i == 0 and tag != 'n10': out[f'retro_r2_{tag}'] = _retro_r2(m, H, x, self.BACK)
                out[f'test_acc_{tag}'] = ok / len(self.yte)
        return out
    def census_forward(self, m, dev): m(self.Rte_d[:256])

def solve_width(task, act, target, cache={}):
    """width whose parameter count is closest to target (frozen shape parameters count too)"""
    key = (task.name, getattr(task, 'V', None), act, target)
    if key not in cache:
        best = None
        for w in task.width_candidates():
            n = sum(p.numel() for p in task.model(w, act).parameters())
            if best is None or abs(n - target) < abs(best[1] - target): best = (w, n)
            if n > 1.5 * target: break
        cache[key] = best
    return cache[key]
