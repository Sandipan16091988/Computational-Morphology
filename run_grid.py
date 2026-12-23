"""run_grid.py: the cells of AGRNU_morph_grid.ipynb as one script, for long unattended runs on the desktop.
Generated from the notebook (same code). Usage: python -u run_grid.py [--smoke]
Writes grid_log.txt (smoke: smoke_log.txt) next to this file; keeps Windows awake while it runs; refuses to run twice at once.
To stop after the current run: create a file named STOP next to this file (stop_grid.bat does). It is removed at the next start."""
import os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE)
_SMOKE = '--smoke' in sys.argv
LOG = os.path.join(HERE, 'smoke_log.txt' if _SMOKE else 'grid_log.txt')
class _Tee:
    def __init__(self, *s): self.s = [x for x in s if x is not None]
    def write(self, t):
        for x in self.s: x.write(t); x.flush()
    def flush(self):
        for x in self.s: x.flush()
_logf = open(LOG, 'a', encoding='utf-8', buffering=1)
sys.stdout = _Tee(sys.__stdout__, _logf); sys.stderr = _Tee(sys.__stderr__, _logf)
print('\n==== start', time.strftime('%Y-%m-%d %H:%M:%S'), 'smoke' if _SMOKE else 'grid', '====', flush=True)
if os.name == 'nt':
    import ctypes, msvcrt
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)      # keep the PC awake while this process runs
    _lock = open(os.path.join(HERE, 'smoke.lock' if _SMOKE else 'grid.lock'), 'w')
    try: msvcrt.locking(_lock.fileno(), msvcrt.LK_NBLCK, 1)
    except OSError: print('another copy is already running: exiting'); sys.exit(0)
if not _SMOKE and os.path.exists(os.path.join(HERE, 'STOP')): os.remove(os.path.join(HERE, 'STOP'))


# 0. Setup
SMOKE = _SMOKE                                # True: fake data and one tiny run per block and task, in a separate folder (minutes)
DESKTOP_ROOT = r'E:\AGRNUARCHIVE\agrnu_morph'
COLAB_ROOT = '/content/drive/MyDrive/agrnu_morph'
ONLY_DEVICE = None                           # None: every task. 'cuda' or 'cpu': only that device's tasks, so a second copy of this
                                             # notebook can run the CPU tasks side by side (start it after step 5 has finished)
SKIP_TASKS = ()                              # e.g. ('fsdd_speaker',) to pause a task without changing any run id
RETRY_FAILED = False                         # True: retry runs that stopped with an error (their FAILED file holds the traceback)
CPU_SET = 10                                 # desktop: logical CPUs this process may use; the first ones (0, 1 = one physical core)
                                             # stay free for Windows. None: all. Not used on Colab
THREADS = None                               # torch threads inside CPU_SET. None: one per physical core or one per logical CPU,
                                             # whichever is faster, timed once and kept in env/threads_<machine>_<n>cpu.json
WORKERS = 'auto'                             # desktop CPU runs side by side, each worker on its own CPUs (v7). 'auto': time a
                                             # few layouts once (env/layout_<machine>_<n>cpu.json) and keep the fastest that fits
                                             # in memory; 1: one run at a time, as before; (5, 2): 5 workers x 2 threads, untimed
RAM_RESERVE_GB = 2.0                         # memory left free for Windows and other programs when deciding how many workers fit
LOW_PRIORITY = True                          # desktop: below-normal priority, so Windows stays responsive
APPROVE_TIER = 1                             # Colab only: highest size tier to run without asking (2: up to 100K). The desktop
                                             # asks in a message box when a tier is finished, and remembers a Yes in env/
DEVICE_PER_MACHINE = True                    # True: each machine trains each task on its own fastest device (every run's config.json
                                             # records device and machine). False: keep the first machine's choice (env/pilot_timing.json)
import os, sys, json, time, platform
SESSION_T0 = time.time()
try:
    from google.colab import drive; drive.mount('/content/drive'); IN_COLAB = True
except ImportError:
    IN_COLAB = False
ROOT = (COLAB_ROOT if IN_COLAB else DESKTOP_ROOT) + ('_smoke' if SMOKE else '')
STOP_FILE = os.path.join(os.path.dirname(ROOT), 'STOP')   # create this file to stop after the current run (stop_grid.bat does)
BUDGET_HOURS = 3.3 if IN_COLAB else 168      # stop starting new runs after this long; run the notebook again to continue
os.makedirs('agrnu_code', exist_ok=True)
if os.path.abspath('agrnu_code') not in sys.path: sys.path.insert(0, os.path.abspath('agrnu_code'))
import torch
CUDA = torch.cuda.is_available()
def time_left(): return BUDGET_HOURS * 3600 - (time.time() - SESSION_T0)
print('ROOT', ROOT, '| machine', platform.node(), '| GPU:', torch.cuda.get_device_name(0) if CUDA else 'none', '| torch', torch.__version__)
def pin_cpus(n):
    """keep this process on the last n logical CPUs (the first ones stay free); returns that list, or None if it failed"""
    cpus = list(range(os.cpu_count() - n, os.cpu_count()))
    try:
        if os.name == 'nt':
            import ctypes; k = ctypes.windll.kernel32
            k.GetCurrentProcess.restype = ctypes.c_void_p
            k.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]; k.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
            h = k.GetCurrentProcess()
            if not k.SetProcessAffinityMask(h, sum(1 << c for c in cpus)): raise OSError(f'SetProcessAffinityMask error {k.GetLastError()}')
            if LOW_PRIORITY and not k.SetPriorityClass(h, 0x00004000): print('could not lower the priority (error', k.GetLastError(), ')')
        else:
            os.sched_setaffinity(0, cpus)
        return cpus
    except Exception as e:
        print('could not restrict the CPUs, using all of them:', e); return None
CPUS = pin_cpus(CPU_SET) if (CPU_SET and not IN_COLAB and os.cpu_count() > CPU_SET) else None
if CPUS: torch.set_num_threads(min(torch.get_num_threads(), len(CPUS)))     # never more torch threads than allowed CPUs
print('CPU cores (logical):', os.cpu_count(), '| this process may use:', CPUS if CPUS else 'all', '| torch threads (default):', torch.get_num_threads())
if not SMOKE and not IN_COLAB:
    try: import torchvision, pandas
    except ImportError as e: raise SystemExit(f'missing package ({e.name}): pip install torchvision pandas in this environment')

open('agrnu_code/agrnu_core.py', 'w').write('"""agrnu_core.py: the AGRNU unit, static baselines and the two architectures of the morphology grid.\n\nSeqNet is attn_toy.AttnNet generalised to any input size and read-out, with the same parameter names: loaded with an\nAttnNet state_dict it gives the same outputs. ConvNet is the unnormalised MNIST CNN: every conv is followed by AGRNU with\nits stage-1 RMS norm across channels, or by the same RMS norm and a static activation.\n"""\nimport torch, torch.nn as nn, torch.nn.functional as F\n\nACTS = (\'agrnu\', \'agrnu_frozen\', \'gelu\', \'silu\', \'mish\')\nSHAPE_NAMES = (\'tau\', \'p\', \'gain\', \'a\', \'b\', \'gamma\', \'c_raw\')\nINIT = dict(tau=0., p=0., gain=1., a=1e-2, b=0., gamma=1., c_raw=5.)\n\ndef rms_norm(z, dim):\n    return z / ((z.pow(2).mean(dim, keepdim=True) + 1e-8).sqrt() + 1e-6)\n\nclass AGRNU(nn.Module):\n    """one set of 7 parameters per unit. shape: parameter shape; norm_dim: dimension of the stage-1 RMS norm (None: no stage 1);\n    spatial: units index dim 1 of (B, C, H, W) inputs; frozen: shape parameters get no gradient (the frozen-at-init control)"""\n    def __init__(self, shape, norm_dim=None, spatial=False, frozen=False):\n        super().__init__()\n        for k in SHAPE_NAMES: setattr(self, k, nn.Parameter(torch.full(shape, float(INIT[k])), requires_grad=not frozen))\n        self.norm_dim, self.spatial, self.capture, self._cap = norm_dim, spatial, False, []\n    def _v(self, t): return t.view(1, -1, 1, 1) if self.spatial else t\n    def forward(self, z):\n        if self.norm_dim is not None: z = rms_norm(z, self.norm_dim)\n        if self.capture: self._cap.append(z.detach())            # the unit\'s input before gamma, for the census\n        z = z * self._v(self.gamma); c = F.softplus(self._v(self.c_raw)); zc = c * torch.tanh(z / c)\n        gate = torch.tanh((z - F.softplus(self._v(self.tau))) * F.softplus(self._v(self.p)))\n        return gate * torch.sigmoid(z) * self._v(self.gain) + torch.tanh(self._v(self.a) * z + self._v(self.b)) * zc\n\nclass Static(nn.Module):\n    """GELU / SiLU / Mish, with the same RMS norm wherever AGRNU would have its stage 1"""\n    def __init__(self, kind, norm_dim=None):\n        super().__init__(); self.kind, self.norm_dim = kind, norm_dim\n    def forward(self, z):\n        if self.norm_dim is not None: z = rms_norm(z, self.norm_dim)\n        return {\'gelu\': F.gelu, \'silu\': F.silu, \'mish\': F.mish}[self.kind](z)\n\ndef make_act(act, shape, norm_dim=None, spatial=False):\n    if act in (\'agrnu\', \'agrnu_frozen\'): return AGRNU(shape, norm_dim, spatial, frozen=(act == \'agrnu_frozen\'))\n    return Static(act, norm_dim)\n\nclass Attn(nn.Module):\n    """AGRNU linear attention head(s): S_t = g_t S_{t-1} + phi_k(k_t) v_t^T,  o_t = S_t^T phi_q(q_t)"""\n    def __init__(self, d_in, H, hd, d_out, act):\n        super().__init__(); self.H, self.hd = H, hd\n        self.q, self.k, self.v = nn.Linear(d_in, H * hd), nn.Linear(d_in, H * hd), nn.Linear(d_in, H * hd)\n        self.fq, self.fk = make_act(act, (H, hd), norm_dim=-1), make_act(act, (H, hd), norm_dim=-1)\n        self.g = nn.Linear(d_in, H); nn.init.constant_(self.g.bias, 2.94)          # decay starts near 0.95\n        self.o = nn.Linear(H * hd, d_out)\n    def step(self, u, S):\n        B = u.shape[0]; sh = lambda t: t.view(B, self.H, self.hd)\n        q, k, v = self.fq(sh(self.q(u))), self.fk(sh(self.k(u))), sh(self.v(u))\n        g = torch.sigmoid(self.g(u))[:, :, None, None]\n        S = g * S + k[..., :, None] * v[..., None, :]\n        return self.o(torch.einsum(\'bhi,bhij->bhj\', q, S).reshape(B, -1)), S\n\nclass SeqNet(nn.Module):\n    """two leaky AGRNU layers with linear attention (2 heads over the input, 1 over layer 1); op: main read-out,\n    retro: separate retrodiction read-out (n_retro > 0), conf only to load attn_toy checkpoints"""\n    def __init__(self, d_in, d, n_op, act, n_retro=0, with_conf=False, rho0=-2.2):\n        super().__init__(); assert d % 2 == 0; self.d = d\n        self.W1, self.U1, self.act1 = nn.Linear(d_in, d), nn.Linear(d, d, bias=False), make_act(act, (d,))\n        self.W2, self.U2, self.act2 = nn.Linear(d, d), nn.Linear(d, d, bias=False), make_act(act, (d,))\n        self.att1, self.att2 = Attn(d_in, 2, d // 2, d, act), Attn(d, 1, d, d, act)\n        self.rho1, self.rho2 = nn.Parameter(torch.full((d,), rho0)), nn.Parameter(torch.full((d,), rho0))\n        for U in (self.U1, self.U2): nn.init.uniform_(U.weight, -0.5 * (2 / d) ** 0.5, 0.5 * (2 / d) ** 0.5)\n        self.op = nn.Linear(d, n_op)\n        if with_conf: self.conf = nn.Linear(d, 1)\n        self.retro = nn.Linear(d, n_retro) if n_retro else None\n    def forward(self, x, noise=0.0, g=None):\n        B, T, d = x.shape[0], x.shape[1], self.d\n        h1, h2 = x.new_zeros(B, d), x.new_zeros(B, d)\n        S1, S2 = x.new_zeros(B, 2, d // 2, d // 2), x.new_zeros(B, 1, d, d); H2 = []\n        a1, a2 = torch.sigmoid(self.rho1), torch.sigmoid(self.rho2)\n        for t in range(T):\n            u = x[:, t]\n            o1, S1 = self.att1.step(u, S1)\n            h1 = (1 - a1) * h1 + a1 * self.act1(self.W1(u) + self.U1(h1) + o1)\n            o2, S2 = self.att2.step(h1, S2)\n            h2 = (1 - a2) * h2 + a2 * self.act2(self.W2(h1) + self.U2(h2) + o2)\n            if noise:\n                h1 = h1 + noise * torch.randn(h1.shape, generator=g, device=h1.device)\n                h2 = h2 + noise * torch.randn(h2.shape, generator=g, device=h2.device)\n            H2.append(h2)\n        return torch.stack(H2, 1)\n\nclass ConvNet(nn.Module):\n    """unnormalised CNN: conv c -> 2c (stride 2) -> 2c (stride 2), each followed by the activation, global mean pool, linear"""\n    def __init__(self, c, act, n_cls=10):\n        super().__init__()\n        self.c1, self.a1 = nn.Conv2d(1, c, 3, padding=1), make_act(act, (c,), norm_dim=1, spatial=True)\n        self.c2, self.a2 = nn.Conv2d(c, 2 * c, 3, stride=2, padding=1), make_act(act, (2 * c,), norm_dim=1, spatial=True)\n        self.c3, self.a3 = nn.Conv2d(2 * c, 2 * c, 3, stride=2, padding=1), make_act(act, (2 * c,), norm_dim=1, spatial=True)\n        self.fc = nn.Linear(2 * c, n_cls)\n    def forward(self, x):\n        return self.fc(self.a3(self.c3(self.a2(self.c2(self.a1(self.c1(x)))))).mean((2, 3)))\n\ndef agrnu_named(model): return [(n, m) for n, m in model.named_modules() if isinstance(m, AGRNU)]\ndef shape_params(model): return [p for _, m in agrnu_named(model) for p in m.parameters()]\ndef n_params(model): return sum(p.numel() for p in model.parameters())\n')

open('agrnu_code/agrnu_census.py', 'w').write('"""agrnu_census.py: calibrated shape census for AGRNU units (15-16 Dec 2026).\n\nA unit is described by its 7 AGRNU parameters and by samples of the inputs z it actually receives.\n  1. Range: the curve is read over the 5-95 % range of those inputs (not a fixed [-4, 4] grid).\n  2. Moved: mean |f - f_init| over that range; a unit at or below MOVED_THR is \'unchanged\'.\n  3. Shape: from turns of the curve that are at least DEPTH x its range (smaller wiggles ignored):\n     rising, falling, V-rectifier (down then up), bump (up then down), wiggle (more turns), flat.\nReport results at several MOVED_THR values (e.g. 0.05 / 0.1 / 0.2) and DEPTH values (0.05 / 0.10):\nabsolute \'unchanged\' shares depend strongly on MOVED_THR.\n"""\nimport numpy as np, torch, torch.nn.functional as F\n\nMOVED_THR, DEPTH, PCT, NPTS = 0.1, 0.05, (5, 95), 401\nNAMES = (\'tau\', \'p\', \'gain\', \'a\', \'b\', \'gamma\', \'c_raw\')\nINIT = dict(tau=0., p=0., gain=1., a=1e-2, b=0., gamma=1., c_raw=5.)      # torch.full init in causeside_toy / attn_toy\n\ndef agrnu_curve(z, tau, p, gain, a, b, gamma, c_raw):\n    """one channel\'s AGRNU transfer curve (stages 2-3; for stage-1 units pass z after the RMS norm)"""\n    z = z * gamma; c = F.softplus(c_raw); zc = c * torch.tanh(z / c)\n    return torch.tanh((z - F.softplus(tau)) * F.softplus(p)) * torch.sigmoid(z) * gain + torch.tanh(a * z + b) * zc\n\ndef zigzag(y, depth=DEPTH):\n    rng = y.max() - y.min()\n    if rng < 1e-3: return \'flat\'\n    h = depth * rng; lo = hi = y[0]; d = 0; ext = y[0]; turns = []\n    for v in y[1:]:\n        if d == 0:\n            lo, hi = min(lo, v), max(hi, v)\n            if hi - v >= h: d, ext = -1, v; turns.append(-1)\n            elif v - lo >= h: d, ext = 1, v; turns.append(1)\n        elif d == 1:\n            if v > ext: ext = v\n            elif ext - v >= h: d, ext = -1, v; turns.append(-1)\n        else:\n            if v < ext: ext = v\n            elif v - ext >= h: d, ext = 1, v; turns.append(1)\n    return {(1,): \'rising\', (-1,): \'falling\', (-1, 1): \'V-rectifier\', (1, -1): \'bump\'}.get(tuple(turns), \'wiggle\')\n\ndef classify(params, z_samples, moved_thr=MOVED_THR, depth=DEPTH, init=INIT):\n    """params: dict of the 7 scalar parameters; z_samples: 1-D array of inputs the unit received"""\n    lo, hi = np.percentile(np.asarray(z_samples), PCT); z = torch.linspace(float(lo), float(hi), NPTS)\n    with torch.no_grad():\n        y = agrnu_curve(z, **{k: torch.as_tensor(params[k], dtype=torch.float32) for k in NAMES}).numpy()\n        y0 = agrnu_curve(z, **{k: torch.tensor(init[k]) for k in NAMES}).numpy()\n    moved = float(np.abs(y - y0).mean())\n    return dict(used_lo=float(lo), used_hi=float(hi), moved=moved, shape=\'unchanged\' if moved <= moved_thr else zigzag(y, depth),\n                shape_any=zigzag(y, depth))      # shape_any: shape ignoring the moved test\n\ndef census_attn_toy(m, A, n=500, seed=7):\n    """every AGRNU unit of attn_toy.AttnNet: post-layer neurons and attention q/k feature-map channels"""\n    Z = A.unit_inputs(m, n=n, seed=seed); rows = []\n    for L, act in ((1, m.act1), (2, m.act2)):\n        for j in range(m.d):\n            r = classify({k: getattr(act, k)[j].detach() for k in NAMES}, Z[f\'post {L}\'][:, j].numpy())\n            rows.append(dict(group=f\'post-layer L{L}\', head=0, unit=j, **r))\n    for L, at in ((1, m.att1), (2, m.att2)):\n        for which, fm in ((\'q\', at.fq), (\'k\', at.fk)):\n            for h in range(at.H):\n                for j in range(at.hd):\n                    r = classify({k: getattr(fm, k)[h, j].detach() for k in NAMES}, Z[f\'{which} {L}\'][:, h, j].numpy())\n                    rows.append(dict(group=f\'attention q/k L{L}\', head=h + 1, unit=j, kind=which, **r))\n    return rows\n')

open('agrnu_code/morph_runs.py', 'w').write('"""morph_runs.py: folder layout and bookkeeping for the AGRNU morphology runs (16 Dec 2026).\n\n<root>/                                   e.g. /content/drive/MyDrive/agrnu_morph  (no personal names in paths)\n  code/                                   exact code files used + code_hash.txt\n  manifest.csv                            one row per planned run: run_id, config fields, status\n  env/session_<stamp>.json                python / torch / CUDA versions, GPU, pip freeze\n  runs/<task>/<act>/<size>/<loss>/seed<k>/            RELEASED (supplement / Zenodo)\n      seed<k>_<run_id>/  config.json  log.jsonl  ckpt/step_XXXXXXX.pt  ckpt/final.pt  eval.json  census.csv  DONE\n  private/<task>/<act>/<size>/<loss>/seed<k>/         NEVER RELEASED: detail for later analysis and design work\n      detail.json                         every AGRNU unit at every checkpoint: raw + derived parameters, input\n                                          percentiles, saturation reach, sampled curves, moved, shape\n  results/                                written only by aggregate(): runs_summary.csv, census_summary.csv, figures/\n\nA run counts as finished only when DONE exists (written last). start() wipes a half-written run.\nv2 (16 Dec 2026): run folders end in the run id, so two configs can never share a folder (v1 folders \'seed<k>\' let the\nlearning-rate check\'s practice runs collide); migrate_v1() renames v1 folders; aggregate() takes the current grid\'s run ids;\nsupersede() moves finished runs that are no longer in the grid to superseded/ (kept, never deleted).\nv6 (17 Dec 2026): ID field fw_fit for the cross-fitted fourwave future term.\n"""\nimport os, json, hashlib, shutil, time, platform, subprocess, glob, csv\nimport numpy as np, torch, torch.nn.functional as F\nimport agrnu_census as G\n\nID_FIELDS = (\'task\', \'act\', \'size\', \'loss\', \'seed\', \'steps\', \'lr_net\', \'lr_shape\', \'train_noise\', \'retro_K\', \'fw_fit\')\n# fw_fit (v6) is set only in fourwave configs, so every other run id is unchanged; run_id() hashes only the fields present\nSCHEMA = \'agrnu-morph-detail/1\'\n\ndef run_id(cfg):\n    key = json.dumps({k: cfg[k] for k in ID_FIELDS if k in cfg}, sort_keys=True)\n    return hashlib.sha1(key.encode()).hexdigest()[:12]\n\ndef rel(cfg):\n    return os.path.join(cfg[\'task\'], cfg[\'act\'], str(cfg[\'size\']), cfg[\'loss\'], f"seed{cfg[\'seed\']}_{run_id(cfg)}")\n\ndef init_root(root):\n    for d in (\'code\', \'env\', \'runs\', \'private\', \'results/figures\'): os.makedirs(os.path.join(root, d), exist_ok=True)\n    readme = os.path.join(root, \'private\', \'README.md\')\n    if not os.path.exists(readme):\n        open(readme, \'w\').write(f"# private/ (never released)\\nOne detail.json per run, schema {SCHEMA}: see morph_runs.unit_detail for fields.\\n")\n\ndef snapshot_code(root, files):\n    """copy the code files into code/<hash>/ (one folder per code version) and return the hash"""\n    h = hashlib.sha1()\n    for f in sorted(files): h.update(os.path.basename(f).encode()); h.update(open(f, \'rb\').read().replace(b\'\\r\\n\', b\'\\n\'))  # same hash on Windows\n    code_hash = h.hexdigest()[:12]; dst = os.path.join(root, \'code\', code_hash); os.makedirs(dst, exist_ok=True)\n    for f in files: shutil.copy(f, os.path.join(dst, os.path.basename(f)))\n    return code_hash\n\ndef session_env(root):\n    info = dict(time=time.strftime(\'%Y-%m-%d %H:%M:%S\'), python=platform.python_version(), torch=torch.__version__,\n                cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)\n    import sys\n    try: info[\'pip_freeze\'] = subprocess.run([sys.executable, \'-m\', \'pip\', \'freeze\'], capture_output=True, text=True, timeout=120).stdout.splitlines()\n    except Exception as e: info[\'pip_freeze\'] = f\'unavailable: {e}\'\n    path = os.path.join(root, \'env\', f"session_{time.strftime(\'%Y%m%d_%H%M%S\')}.json"); json.dump(info, open(path, \'w\'), indent=1)\n    return path\n\ndef write_manifest(root, cfgs):\n    path = os.path.join(root, \'manifest.csv\'); fields = [\'run_id\', \'path\'] + list(ID_FIELDS) + [\'status\']\n    rels = [rel(c) for c in cfgs]; assert len(set(rels)) == len(rels), \'two configs map to the same run folder\'\n    old = {}                                                      # the manifest lists exactly the current grid\n    for c in cfgs:\n        rid = run_id(c); d = os.path.join(root, \'runs\', rel(c))\n        st = \'done\' if os.path.exists(os.path.join(d, \'DONE\')) else \'failed\' if os.path.exists(os.path.join(d, \'FAILED\')) else \'pending\'\n        old[rid] = {**{k: c.get(k, \'\') for k in ID_FIELDS}, \'run_id\': rid, \'path\': rel(c), \'status\': st}\n    tmp = path + \'.tmp\'\n    with open(tmp, \'w\', newline=\'\') as f:\n        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(old.values())\n    os.replace(tmp, path)                                         # atomic: two notebooks may share the folder\n    return path\n\ndef migrate_v1(root):\n    """rename v1 run folders \'seed<k>\' to \'seed<k>_<run_id>\' (run id read from their config.json), in runs/ and private/"""\n    moved = 0\n    for cfgp in glob.glob(os.path.join(root, \'runs\', \'*\', \'*\', \'*\', \'*\', \'seed*\', \'config.json\')):\n        d = os.path.dirname(cfgp); base = os.path.basename(d)\n        if \'_\' in base: continue\n        rid = json.load(open(cfgp))[\'run_id\']; new = d + \'_\' + rid\n        pd_old = d.replace(os.path.join(root, \'runs\'), os.path.join(root, \'private\'), 1); pd_new = pd_old + \'_\' + rid\n        os.rename(d, new); moved += 1\n        if os.path.isdir(pd_old): os.rename(pd_old, pd_new)\n    return moved\n\ndef supersede(root, keep_ids):\n    """move run folders whose run id is not in keep_ids to superseded/ (runs and private); nothing is deleted"""\n    moved = 0\n    for cfgp in glob.glob(os.path.join(root, \'runs\', \'*\', \'*\', \'*\', \'*\', \'seed*\', \'config.json\')):\n        d = os.path.dirname(cfgp); rid = json.load(open(cfgp)).get(\'run_id\')\n        if rid in keep_ids: continue\n        r = os.path.relpath(d, os.path.join(root, \'runs\'))\n        for top in (\'runs\', \'private\'):\n            src = os.path.join(root, top, r)\n            if os.path.isdir(src):\n                dst = os.path.join(root, \'superseded\', top, r); os.makedirs(os.path.dirname(dst), exist_ok=True); shutil.move(src, dst)\n        moved += 1\n    return moved\n\nclass Run:\n    def __init__(self, root, cfg, code_hash):\n        self.cfg = {**cfg, \'run_id\': run_id(cfg), \'code_hash\': code_hash}\n        self.dir = os.path.join(root, \'runs\', rel(cfg)); self.pdir = os.path.join(root, \'private\', rel(cfg)); self.detail = []\n    def is_done(self): return os.path.exists(os.path.join(self.dir, \'DONE\'))\n    def is_failed(self): return os.path.exists(os.path.join(self.dir, \'FAILED\'))\n    def fail(self, text):\n        os.makedirs(self.dir, exist_ok=True); open(os.path.join(self.dir, \'FAILED\'), \'w\').write(text)\n    def start(self):\n        for d in (self.dir, self.pdir):\n            if os.path.exists(d): shutil.rmtree(d)\n            os.makedirs(d)\n        os.makedirs(os.path.join(self.dir, \'ckpt\'))\n        json.dump(self.cfg, open(os.path.join(self.dir, \'config.json\'), \'w\'), indent=1)\n    def log(self, step, **metrics):\n        with open(os.path.join(self.dir, \'log.jsonl\'), \'a\') as f: f.write(json.dumps({\'step\': step, **metrics}) + \'\\n\')\n    def checkpoint(self, model, step, units, final=False):\n        """units: list of (group, head, unit, params, z_samples) for every AGRNU unit at this checkpoint"""\n        torch.save(model.state_dict(), os.path.join(self.dir, \'ckpt\', \'final.pt\' if final else f\'step_{step:07d}.pt\'))\n        rows = [dict(step=step, group=g, head=h, unit=u, **G.classify(p, z)) for g, h, u, p, z in units]\n        self.detail.append(dict(step=step, final=final, units=[unit_detail(g, h, u, p, z) for g, h, u, p, z in units]))\n        return rows\n    def finish(self, eval_dict, census_rows):\n        json.dump(eval_dict, open(os.path.join(self.dir, \'eval.json\'), \'w\'), indent=1)\n        fields = list(census_rows[0]) if census_rows else [\'step\', \'group\', \'head\', \'unit\', \'used_lo\', \'used_hi\', \'moved\', \'shape\', \'shape_any\']\n        with open(os.path.join(self.dir, \'census.csv\'), \'w\', newline=\'\') as f:      # header only for static activations\n            w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(census_rows)\n        json.dump(dict(schema=SCHEMA, run_id=self.cfg[\'run_id\'], config=self.cfg, checkpoints=self.detail),\n                  open(os.path.join(self.pdir, \'detail.json\'), \'w\'))\n        open(os.path.join(self.dir, \'DONE\'), \'w\').close()\n\ndef _r(x, n=4): return [round(float(v), n) for v in np.atleast_1d(x)]\n\ndef unit_detail(group, head, unit, params, z, npts=17):\n    """private record of one unit: raw parameters, derived quantities, inputs, curves, census"""\n    p = {k: float(params[k]) for k in G.NAMES}; z = np.asarray(z)\n    c = float(F.softplus(torch.tensor(p[\'c_raw\']))); pct = np.percentile(z, [1, 5, 25, 50, 75, 95, 99])\n    lo, hi = pct[1], pct[5]; tt = lambda v: {k: torch.tensor(val) for k, val in v.items()}\n    with torch.no_grad():\n        zu = torch.linspace(float(lo), float(hi), npts); zg = torch.linspace(-4, 4, npts)\n        cu, cg = G.agrnu_curve(zu, **tt(p)).numpy(), G.agrnu_curve(zg, **tt(p)).numpy()\n    cls = G.classify(p, z)\n    return dict(group=group, head=head, unit=unit, params=_r(list(p.values()), 5),\n                derived=dict(c=round(c, 5), threshold=round(float(F.softplus(torch.tensor(p[\'tau\']))), 5),\n                             slope=round(float(F.softplus(torch.tensor(p[\'p\']))), 5),\n                             arm_limit_pos=round(p[\'gain\'] + np.sign(p[\'a\']) * c, 5), arm_limit_neg=round(float(np.sign(p[\'a\']) * c), 5),\n                             reach=round(float(max(abs(lo), abs(hi)) * abs(p[\'gamma\']) / c), 5)),\n                z_pct_1_5_25_50_75_95_99=_r(pct), curve_used=_r(cu), curve_grid_m4_4=_r(cg),\n                moved=round(cls[\'moved\'], 5), shape=cls[\'shape\'], shape_any=cls[\'shape_any\'])\n\ndef aggregate(root, run_ids=None):\n    """results/runs_summary.csv (one row per finished run of the grid: run_ids) and results/census_summary.csv"""\n    runs, cen = [], []\n    for done in glob.glob(os.path.join(root, \'runs\', \'**\', \'DONE\'), recursive=True):\n        d = os.path.dirname(done); cfg = json.load(open(os.path.join(d, \'config.json\'))); ev = json.load(open(os.path.join(d, \'eval.json\')))\n        if run_ids is not None and cfg.get(\'run_id\') not in run_ids: continue\n        rows = list(csv.DictReader(open(os.path.join(d, \'census.csv\'))))\n        fin = [r for r in rows if int(r[\'step\']) == max(int(r[\'step\']) for r in rows)] if rows else []\n        row = {k: cfg.get(k) for k in (\'run_id\', \'code_hash\', \'block\', \'width\') + ID_FIELDS}\n        row.update({k: v for k, v in ev.items() if isinstance(v, (int, float))})\n        for g in sorted({r[\'group\'] for r in fin}):\n            gr = [r for r in fin if r[\'group\'] == g]\n            for s in (\'unchanged\', \'V-rectifier\', \'rising\', \'bump\', \'falling\', \'wiggle\', \'flat\'):\n                row[f\'{g}|{s}\'] = sum(r[\'shape\'] == s for r in gr) / len(gr)\n        runs.append(row)\n    if not runs: return None\n    keys = sorted({k for r in runs for k in r}, key=lambda k: (k not in (\'run_id\', \'code_hash\', \'block\', \'width\') + ID_FIELDS, k))\n    path = os.path.join(root, \'results\', \'runs_summary.csv\')\n    with open(path, \'w\', newline=\'\') as f:\n        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(runs)\n    import pandas as pd\n    df = pd.read_csv(path); share = [c for c in df.columns if \'|\' in c]\n    if not share: return path\n    by = [k for k in (\'task\', \'act\', \'size\', \'loss\', \'train_noise\', \'retro_K\') if k in df.columns]\n    summ = df.groupby(by, dropna=False)[share].agg([\'mean\', \'min\', \'max\']); summ.columns = [f\'{a}|{b}\' for a, b in summ.columns]\n    summ.insert(0, \'n_seeds\', df.groupby(by, dropna=False).size()); summ.reset_index().to_csv(os.path.join(root, \'results\', \'census_summary.csv\'), index=False)\n    return path\n\n\ndef units_attn_toy(m, A, n=500, seed=7):\n    """(group, head, unit, params, z_samples) for every AGRNU unit of attn_toy.AttnNet"""\n    Z = A.unit_inputs(m, n=n, seed=seed); out = []\n    for L, act in ((1, m.act1), (2, m.act2)):\n        for j in range(m.d): out.append((f\'post-layer L{L}\', 0, j, {k: getattr(act, k)[j].item() for k in G.NAMES}, Z[f\'post {L}\'][:, j].numpy()))\n    for L, at in ((1, m.att1), (2, m.att2)):\n        for w, fm in ((\'q\', at.fq), (\'k\', at.fk)):\n            for h in range(at.H):\n                for j in range(at.hd): out.append((f\'attention {w} L{L}\', h + 1, j, {k: getattr(fm, k)[h, j].item() for k in G.NAMES}, Z[f\'{w} {L}\'][:, h, j].numpy()))\n    return out\n')

open('agrnu_code/tasks.py', 'w').write('"""tasks.py: the tasks of the morphology grid, their losses, evaluations and census inputs.\n\nGrid tasks (v6, 17 Dec 2026), all on the same SeqNet so that modality is the only thing that changes:\nfourwave      cross-modal: a past wave (delta/square/bell/sine, size 0.5-2) on channel 0 at t=5, a probe wave on channel 1 at\n              t=40, 60 steps. landscape = present + future; cause: + 0.7 x retrodiction of the past wave on the last K states.\n              v6: with cfg[\'fw_fit\'] = \'xfit_l1\' the training future term is a held-out R^2 within the batch (ridge lam 1,\n              fit on one half, scored on the other): the in-batch R^2 reaches 1.000 on random features once width + 1 >= batch.\ncharlm        language: Tiny Shakespeare, next character; cause: + 0.7 x name the character at t-4 from the state at t\nfsdd_digit    audio: Free Spoken Digit Dataset v1.0.10, 40-band log-mel, 80 frames; spoken digit (10 classes)\nfsdd_speaker  audio, second task on the same clips: who is speaking (6 speakers)\nlorenz        physics: Lorenz-63 with per-episode sigma, rho, beta (+-20 %), 64 noisy observed states; predict the next state\nmnist_rows    vision: MNIST as 28 rows; digit from the last state\ncause for fsdd_*, lorenz, mnist_rows: + 0.7 x recover the input 4 steps back from the state at t, as charlm does.\nNot in the v6 grid: procedure (report part 2, 13.1) and mnist on the unnormalised CNN; their code stays for the earlier runs.\nIn \'trad\' runs the retrodiction read-out still trains, on detached states, so it cannot shape the network; every arm is scored\nthe same way. Sequence tasks train under neuron noise (cfg[\'train_noise\']) in both arms.\n"""\nimport math, os, json, hashlib, string, urllib.request\nimport numpy as np, torch, torch.nn.functional as F\nfrom agrnu_core import SeqNet, ConvNet, AGRNU, SHAPE_NAMES, agrnu_named\n\ndef sha256(path):\n    h = hashlib.sha256()\n    with open(path, \'rb\') as f:\n        for b in iter(lambda: f.read(1 << 20), b\'\'): h.update(b)\n    return h.hexdigest()\n\ndef _solve(A, B):\n    """torch.linalg.solve; only if it fails: pseudo-inverse, or NaN when the inputs are not finite (a diverged run)"""\n    try: return torch.linalg.solve(A, B)\n    except RuntimeError:\n        if not (torch.isfinite(A).all() and torch.isfinite(B).all()): return torch.full_like(B, float(\'nan\'))\n        return torch.linalg.pinv(A) @ B\n\ndef ridge(X, Y, lam=1e-3):\n    X = torch.cat([X, torch.ones_like(X[:, :1])], 1)\n    return _solve(X.T @ X + lam * torch.eye(X.shape[1], device=X.device), X.T @ Y)\ndef apply_ridge(w, X): return torch.cat([X, torch.ones_like(X[:, :1])], 1) @ w\n\nclass Task:\n    name, seq, losses, primary = \'\', True, (\'cause\', \'trad\'), \'\'\n    GROUPS = {\'act1\': \'post-layer L1\', \'act2\': \'post-layer L2\', \'att1.fq\': \'attention q L1\', \'att1.fk\': \'attention k L1\',\n              \'att2.fq\': \'attention q L2\', \'att2.fk\': \'attention k L2\', \'a1\': \'conv L1\', \'a2\': \'conv L2\', \'a3\': \'conv L3\'}\n    def width_candidates(self): return range(4, 241, 2)\n    def units(self, m, dev, max_samples=40000):\n        """(group, head, unit, params, z_samples) for every AGRNU unit; z = the unit\'s input before gamma on a fixed batch"""\n        named = agrnu_named(m)\n        if not named: return []\n        for _, a in named: a.capture, a._cap = True, []\n        was = m.training; m.eval()\n        try:\n            with torch.no_grad(): self.census_forward(m, dev)\n        finally:\n            m.train(was)\n        out, rng = [], np.random.default_rng(0)\n        for name, a in named:\n            z = torch.cat(a._cap, 0); a.capture, a._cap = False, []\n            if a.spatial: z = z.transpose(0, 1).reshape(z.shape[1], -1)\n            elif z.dim() == 2: z = z.T\n            else: z = z.permute(1, 2, 0).reshape(-1, z.shape[0])\n            P = {k: getattr(a, k).detach().reshape(-1).cpu() for k in SHAPE_NAMES}\n            hd = a.gamma.shape[-1] if a.gamma.dim() == 2 else None\n            zc = z.cpu().numpy()\n            for i in range(zc.shape[0]):\n                zi = zc[i] if zc.shape[1] <= max_samples else rng.choice(zc[i], max_samples, replace=False)\n                head, unit = (i // hd + 1, i % hd) if hd else (0, i)\n                out.append((self.GROUPS[name], head, unit, {k: float(P[k][i]) for k in SHAPE_NAMES}, zi))\n        return out\n\n# ---------------------------------------------------------------- four-wave\nT_FW, TP, TF, EPS, VAR = 60, 5, 40, 0.05, 1.5 ** 2 / 12\nKINDS = (\'delta\', \'square\', \'bell\', \'sine\')\n\ndef _wave(kind, A, t0):\n    n = A.shape[0]; x = torch.zeros(n, T_FW); t = torch.arange(T_FW, dtype=torch.float32)\n    if kind == \'delta\': x[:, t0] = A\n    elif kind == \'square\': x[:, t0:t0 + 4] = A[:, None]; x[:, t0 + 4:t0 + 8] = -A[:, None]\n    elif kind == \'bell\': x = A[:, None] * torch.exp(-(t - (t0 + 4)) ** 2 / (2 * 1.5 ** 2))\n    elif kind == \'sine\': x[:, t0:t0 + 16] = A[:, None] * torch.sin(2 * math.pi * torch.arange(16) / 8)\n    return x\n\ndef fw_episodes(n, g, dev):\n    """the same draws as causeside_toy.episodes (CPU generator), moved to dev"""\n    A = 0.5 + 1.5 * torch.rand(n, generator=g); Bv = 0.5 + 1.5 * torch.rand(n, generator=g)\n    kp = torch.randint(0, 4, (n,), generator=g); kf = torch.randint(0, 4, (n,), generator=g)\n    x = torch.zeros(n, T_FW, 2)\n    for i, k in enumerate(KINDS):\n        x[:, :, 0] += (kp == i).float()[:, None] * _wave(k, A, TP); x[:, :, 1] += (kf == i).float()[:, None] * _wave(k, Bv, TF)\n    return x.to(dev), A.to(dev), Bv.to(dev), kp.to(dev)\n\ndef r2(feat, y, lam=1e-3):\n    X = torch.cat([feat, torch.ones_like(feat[:, :1])], 1)\n    w = _solve(X.T @ X + lam * torch.eye(X.shape[1], device=X.device), X.T @ y)\n    return (1 - ((y - X @ w) ** 2).sum() / ((y - y.mean()) ** 2).sum()).clamp(0, 1)\n\ndef r2_xfit(feat, y, lam=1e-3, soft=10.0):\n    """held-out R^2 within a batch: fit the ridge on one half, score it on the other, both ways, averaged. Honest at any width\n    (random features score about 0), unlike r2(), which reaches 1.000 once width + 1 >= batch. Floored smoothly at 0,\n    softplus(soft * R^2) / soft (0.07 at R^2 = 0, 1.00 at 1), so the term keeps a gradient while held-out R^2 is still <= 0"""\n    h = feat.shape[0] // 2; out = []\n    for fi, si in ((slice(0, h), slice(h, 2 * h)), (slice(h, 2 * h), slice(0, h))):\n        Xf = torch.cat([feat[fi], torch.ones_like(feat[fi][:, :1])], 1); Xs = torch.cat([feat[si], torch.ones_like(feat[si][:, :1])], 1)\n        if Xf.shape[1] > Xf.shape[0]:                     # more features than samples: the kernel form is better conditioned\n            w = Xf.T @ _solve(Xf @ Xf.T + lam * torch.eye(Xf.shape[0], device=feat.device), y[fi])\n        else:\n            w = _solve(Xf.T @ Xf + lam * torch.eye(Xf.shape[1], device=feat.device), Xf.T @ y[fi])\n        ys = y[si]; out.append(1 - ((ys - Xs @ w) ** 2).sum() / ((ys - ys.mean()) ** 2).sum())\n    r = (out[0] + out[1]) / 2\n    return F.softplus(soft * r) / soft if soft else r.clamp(0, 1)\n\nXFIT_LAM = {\'xfit\': 1e-3, \'xfit_l1\': 1.0}\n\ndef fw_landscape(H2, A, Bv, fit=\'insample\'):\n    """(past, present, future) terms. fit \'xfit_l1\' (v6.1, the grid\'s): past and future as held-out R^2 within the batch with\n    ridge lam 1. \'xfit\' (lam 1e-3) stalls at widths 22 and 32 (future R^2 about 0.03 at 5K and 10K) but trains at 74;\n    lam 1 trains at all three (0.970, 0.978, 0.984 at 375 steps)"""\n    hT = H2[:, -1]; rms = H2.pow(2).mean(-1).sqrt()\n    f = (lambda X, y: r2_xfit(X, y, lam=XFIT_LAM[fit])) if fit in XFIT_LAM else r2\n    return f(hT, A), torch.exp(-((rms - 0.5) / 0.3) ** 2).mean(), f(hT, Bv)\n\nclass FourWave(Task):\n    name, primary = \'fourwave\', \'future_n05\'\n    def load(self, data_dir, fake=False): return dict(fourwave=\'synthetic (generated on the fly)\')\n    def model(self, width, act): return SeqNet(2, width, 5, act, with_conf=True)\n    def train_loss(self, m, g, gn, cfg, dev):\n        x, A, Bv, kp = fw_episodes(cfg[\'batch\'], g, dev)\n        H2 = m(x, noise=cfg[\'train_noise\'], g=gn); _, pr, f = fw_landscape(H2, A, Bv, cfg.get(\'fw_fit\', \'insample\'))\n        land = -(torch.log(EPS + pr) + torch.log(EPS + f)) / 2\n        K = cfg[\'retro_K\']; Hw = H2[:, T_FW - K:]; use = cfg[\'loss\'] == \'cause\'\n        out = m.op(Hw if use else Hw.detach())\n        lo = F.cross_entropy(out[..., :4].reshape(-1, 4), kp.repeat_interleave(K)) + ((out[..., 4] - A[:, None]) ** 2).mean() / VAR\n        return land + (0.7 * lo if use else lo), dict(landscape=land, retro=lo)\n    def evaluate(self, m, cfg, dev, n=2000):\n        out, curves = {}, {}\n        with torch.no_grad():\n            for tag, nz in ((\'clean\', 0.0), (\'n05\', 0.05), (\'n10\', 0.1)):\n                sets = []\n                for s in (999 + cfg[\'seed\'], 1999 + cfg[\'seed\']):\n                    x, A, Bv, kp = fw_episodes(n, torch.Generator().manual_seed(s), dev)\n                    H = m(x, noise=nz, g=torch.Generator(device=dev).manual_seed(s + 7)) if nz else m(x)\n                    sets.append((H, A, Bv, kp))\n                (H1, A1, _, k1), (H2, A2, B2, k2) = sets; tp, sr, ro = [], [], []\n                for t in range(40, 60):\n                    wt = ridge(H1[:, t], F.one_hot(k1, 4).float()); tp.append((apply_ridge(wt, H2[:, t]).argmax(1) == k2).float().mean().item())\n                    ws = ridge(H1[:, t], A1[:, None]); pred = apply_ridge(ws, H2[:, t])[:, 0]\n                    sr.append((1 - ((A2 - pred) ** 2).sum() / ((A2 - A2.mean()) ** 2).sum()).item())\n                    ro.append((m.op(H2[:, t])[:, :4].argmax(1) == k2).float().mean().item())\n                _, pr, f = fw_landscape(H2, A2, B2)\n                out.update({f\'type59_{tag}\': tp[-1], f\'size59_{tag}\': sr[-1], f\'readout_min_{tag}\': min(ro),\n                            f\'future_{tag}\': f.item(), f\'present_{tag}\': pr.item()})\n                curves[tag] = dict(type_probe=tp, size_r2_probe=sr, type_readout=ro)\n        out[\'curves_t40_59\'] = curves\n        return out\n    def census_forward(self, m, dev):\n        m(fw_episodes(500, torch.Generator().manual_seed(7), dev)[0])\n\n# ---------------------------------------------------------------- procedure\nCOMPS = [(i, j) for i in range(6) for j in range(6) if i != j]                      # 30 ordered compositions\n_perm = torch.randperm(30, generator=torch.Generator().manual_seed(1234)).tolist()\nTRAIN_COMPS, HELD_COMPS = [COMPS[i] for i in _perm[:20]], [COMPS[i] for i in _perm[20:]]\nPRIMS, K_SUP, D_PROC = (\'add1\', \'add3\', \'mul2\', \'reverse\', \'roll\', \'swap01\'), 4, 82\n\ndef prim(s, k):\n    if k == 0: return (s + 1) % 10\n    if k == 1: return (s + 3) % 10\n    if k == 2: return (2 * s) % 10\n    if k == 3: return s.flip(-1)\n    if k == 4: return s.roll(1, dims=-1)\n    return s[..., [1, 0, 2, 3]]\n\ndef proc_episodes(n, g, comps, dev):\n    """steps 0..3: support (before, after); step 4: query before + flag; step 5: a support pair\'s before + retro flag"""\n    ci = torch.randint(0, len(comps), (n,), generator=g)\n    st = torch.randint(0, 10, (n, K_SUP + 1, 4), generator=g); out = torch.empty_like(st)\n    for idx, (i, j) in enumerate(comps):\n        sel = ci == idx\n        if sel.any(): out[sel] = prim(prim(st[sel], i), j)\n    rj = torch.randint(0, K_SUP, (n,), generator=g); ar = torch.arange(n)\n    oh = lambda s: F.one_hot(s, 10).float().flatten(-2)\n    x = torch.zeros(n, K_SUP + 2, D_PROC)\n    x[:, :K_SUP, :40], x[:, :K_SUP, 40:80] = oh(st[:, :K_SUP]), oh(out[:, :K_SUP])\n    x[:, K_SUP, :40], x[:, K_SUP, 80] = oh(st[:, K_SUP]), 1.\n    x[:, K_SUP + 1, :40], x[:, K_SUP + 1, 81] = oh(st[ar, rj]), 1.\n    return x.to(dev), out[:, K_SUP].to(dev), out[ar, rj].to(dev)\n\nclass Procedure(Task):\n    name, primary = \'procedure\', \'seen_acc_clean\'\n    def load(self, data_dir, fake=False):\n        return dict(procedure=dict(primitives=PRIMS, train_compositions=TRAIN_COMPS, held_out_compositions=HELD_COMPS, support_pairs=K_SUP))\n    def model(self, width, act): return SeqNet(D_PROC, width, 40, act, n_retro=40)\n    def train_loss(self, m, g, gn, cfg, dev):\n        x, yq, yr = proc_episodes(cfg[\'batch\'], g, TRAIN_COMPS, dev)\n        H = m(x, noise=cfg[\'train_noise\'], g=gn); use = cfg[\'loss\'] == \'cause\'\n        main = F.cross_entropy(m.op(H[:, K_SUP]).view(-1, 10), yq.reshape(-1))\n        hr = H[:, K_SUP + 1]; lo = F.cross_entropy(m.retro(hr if use else hr.detach()).view(-1, 10), yr.reshape(-1))\n        return main + (0.7 * lo if use else lo), dict(main=main, retro=lo)\n    def evaluate(self, m, cfg, dev, n=2000):\n        out = {}\n        with torch.no_grad():\n            for tag, nz in ((\'clean\', 0.0), (\'n05\', 0.05)):\n                for split, comps, s in ((\'seen\', TRAIN_COMPS, 991), (\'unseen\', HELD_COMPS, 992)):\n                    x, yq, yr = proc_episodes(n, torch.Generator().manual_seed(s * 1000 + cfg[\'seed\']), comps, dev)\n                    H = m(x, noise=nz, g=torch.Generator(device=dev).manual_seed(s + 7)) if nz else m(x)\n                    out[f\'{split}_acc_{tag}\'] = (m.op(H[:, K_SUP]).view(-1, 4, 10).argmax(-1) == yq).all(1).float().mean().item()\n                    out[f\'{split}_retro_acc_{tag}\'] = (m.retro(H[:, K_SUP + 1]).view(-1, 4, 10).argmax(-1) == yr).all(1).float().mean().item()\n        return out\n    def census_forward(self, m, dev):\n        m(proc_episodes(500, torch.Generator().manual_seed(7), TRAIN_COMPS, dev)[0])\n\n# ---------------------------------------------------------------- character LM\nTS_URL = \'https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt\'\n\nclass CharLM(Task):\n    name, primary, L, BACK = \'charlm\', \'neg_val_bpc_clean\', 64, 4\n    def load(self, data_dir, fake=False):\n        path = os.path.join(data_dir, \'tinyshakespeare.txt\')\n        if fake:\n            al = string.ascii_letters + \' .,;:!?\\n\'; r = np.random.default_rng(0)\n            text = \'\'.join(r.choice(list(al), 200000)); info = \'FAKE text for smoke tests\'\n        else:\n            if not os.path.exists(path): urllib.request.urlretrieve(TS_URL, path)\n            text = open(path, encoding=\'utf-8\').read(); info = dict(url=TS_URL, file=\'tinyshakespeare.txt\', sha256=sha256(path), chars=len(text))\n        self.chars = sorted(set(text)); self.V = len(self.chars); idx = {c: i for i, c in enumerate(self.chars)}\n        ids = torch.tensor([idx[c] for c in text], dtype=torch.long); n = int(0.9 * len(ids))\n        self.train_ids, self.val_ids = ids[:n], ids[n:]\n        return dict(charlm=dict(source=info, vocab=self.V, split=\'first 90% train / last 10% validation\'))\n    def to(self, dev): self.tr_dev, self.va_dev = self.train_ids.to(dev), self.val_ids.to(dev); return self\n    def model(self, width, act): return SeqNet(self.V, width, self.V, act, n_retro=self.V)\n    def _windows(self, ids, n, g, dev):\n        st = torch.randint(0, len(ids) - self.L - 1, (n,), generator=g).to(dev)\n        return ids[st[:, None] + torch.arange(self.L + 1, device=dev)]\n    def train_loss(self, m, g, gn, cfg, dev):\n        w = self._windows(self.tr_dev, cfg[\'batch\'], g, dev); x = F.one_hot(w[:, :-1], self.V).float()\n        H = m(x, noise=cfg[\'train_noise\'], g=gn); use = cfg[\'loss\'] == \'cause\'\n        main = F.cross_entropy(m.op(H).reshape(-1, self.V), w[:, 1:].reshape(-1))\n        hr = H[:, self.BACK:]; lo = F.cross_entropy(m.retro(hr if use else hr.detach()).reshape(-1, self.V), w[:, :self.L - self.BACK].reshape(-1))\n        return main + (0.7 * lo if use else lo), dict(main=main, retro=lo)\n    def evaluate(self, m, cfg, dev, n=256):\n        out = {}\n        with torch.no_grad():\n            w = self._windows(self.va_dev, n, torch.Generator().manual_seed(4242), dev); x = F.one_hot(w[:, :-1], self.V).float()\n            for tag, nz in ((\'clean\', 0.0), (\'n05\', 0.05)):\n                H = m(x, noise=nz, g=torch.Generator(device=dev).manual_seed(4249)) if nz else m(x)\n                bpc = F.cross_entropy(m.op(H).reshape(-1, self.V), w[:, 1:].reshape(-1)).item() / math.log(2)\n                out[f\'val_bpc_{tag}\'], out[f\'neg_val_bpc_{tag}\'] = bpc, -bpc\n                out[f\'retro_acc_{tag}\'] = (m.retro(H[:, self.BACK:]).argmax(-1) == w[:, :self.L - self.BACK]).float().mean().item()\n        return out\n    def census_forward(self, m, dev):\n        w = self._windows(self.va_dev, 64, torch.Generator().manual_seed(7), dev); m(F.one_hot(w[:, :-1], self.V).float())\n\n# ---------------------------------------------------------------- MNIST\nclass MNIST(Task):\n    name, seq, losses, primary = \'mnist\', False, (\'ce\',), \'test_acc\'\n    def width_candidates(self): return range(2, 81)\n    def load(self, data_dir, fake=False):\n        if fake:\n            g = torch.Generator().manual_seed(0)\n            self.Xtr, self.ytr = torch.randn(4096, 1, 28, 28, generator=g), torch.randint(0, 10, (4096,), generator=g)\n            self.Xte, self.yte = torch.randn(1024, 1, 28, 28, generator=g), torch.randint(0, 10, (1024,), generator=g)\n            return dict(mnist=\'FAKE data for smoke tests\')\n        from torchvision import datasets\n        tr, te = datasets.MNIST(data_dir, train=True, download=True), datasets.MNIST(data_dir, train=False, download=True)\n        f = lambda d: ((d.data.float() / 255 - 0.1307) / 0.3081)[:, None]\n        self.Xtr, self.ytr, self.Xte, self.yte = f(tr), tr.targets, f(te), te.targets\n        raw = os.path.join(data_dir, \'MNIST\', \'raw\')\n        return dict(mnist=dict(source=\'torchvision.datasets.MNIST\', files={fn: sha256(os.path.join(raw, fn)) for fn in sorted(os.listdir(raw))},\n                               train=len(self.ytr), test=len(self.yte), normalisation=\'(x/255 - 0.1307) / 0.3081\'))\n    def to(self, dev): self.Xtr_d, self.ytr_d, self.Xte_d, self.yte_d = self.Xtr.to(dev), self.ytr.to(dev), self.Xte.to(dev), self.yte.to(dev); return self\n    def model(self, width, act): return ConvNet(width, act)\n    def train_loss(self, m, g, gn, cfg, dev):\n        i = torch.randint(0, len(self.ytr), (cfg[\'batch\'],), generator=g).to(dev)\n        loss = F.cross_entropy(m(self.Xtr_d[i]), self.ytr_d[i]); return loss, dict(main=loss)\n    def evaluate(self, m, cfg, dev):\n        with torch.no_grad():\n            correct = sum((m(self.Xte_d[i:i + 1000]).argmax(1) == self.yte_d[i:i + 1000]).sum().item() for i in range(0, len(self.yte), 1000))\n        return dict(test_acc=correct / len(self.yte))\n    def census_forward(self, m, dev): m(self.Xte_d[:256])\n\n# ---------------------------------------------------------------- shared by the v6 sequence tasks\ndef _seq_loss(m, x, y_main, main_fn, cfg, back=4):\n    """main loss + retrodiction of the input `back` steps earlier (cause: 0.7 x, through the network; trad: detached)"""\n    H = m(x, noise=cfg[\'train_noise\'], g=cfg[\'_gn\']); use = cfg[\'loss\'] == \'cause\'\n    main = main_fn(m, H, y_main); hr = H[:, back:]\n    lo = F.mse_loss(m.retro(hr if use else hr.detach()), x[:, :x.shape[1] - back])\n    return main + (0.7 * lo if use else lo), dict(main=main, retro=lo)\n\ndef _retro_r2(m, H, x, back=4):\n    pred = m.retro(H[:, back:]); tgt = x[:, :x.shape[1] - back]\n    return (1 - ((pred - tgt) ** 2).sum() / ((tgt - tgt.mean((0, 1))) ** 2).sum()).item()\n\nNOISES = ((\'clean\', 0.0), (\'n05\', 0.05), (\'n10\', 0.1))\n\n# ---------------------------------------------------------------- spoken digits (audio)\nFSDD_TAG = \'v1.0.10\'\nFSDD_URL = \'https://github.com/Jakobovski/free-spoken-digit-dataset/archive/refs/tags/v1.0.10.zip\'\nFSDD_SHA = \'45a9b976ba3397a2fd5c70a9f2e43c34f442a3a6be47392ecfc41174b678f37e\'   # sorted file names + bytes of the 3,000 wavs\nSR, WIN, HOP, NFFT, NMEL, T_FS, FLOOR = 8000, 200, 80, 512, 40, 80, 1e-3\nN_FS = NFFT + (T_FS - 1) * HOP                                   # 6,832 samples (0.854 s) give exactly 80 frames\n_FSDD = {}\n\ndef mel_filterbank(n_mel=NMEL, n_fft=NFFT, sr=SR):\n    """triangular mel filters with continuous weights on the FFT bin frequencies (no empty low bands)"""\n    hz2mel = lambda f: 2595 * np.log10(1 + f / 700); mel2hz = lambda m: 700 * (10 ** (m / 2595) - 1)\n    edges = mel2hz(np.linspace(hz2mel(0), hz2mel(sr / 2), n_mel + 2)); f = np.linspace(0, sr / 2, n_fft // 2 + 1)\n    lo, c, hi = edges[:-2, None], edges[1:-1, None], edges[2:, None]\n    return torch.tensor(np.maximum(0, np.minimum((f - lo) / (c - lo), (hi - f) / (hi - c))), dtype=torch.float32)\n\ndef fsdd_data(data_dir, fake=False):\n    """(X: clips x 80 frames x 40 log-mel bands, standardised per band on the training frames; digit; speaker; recording index; info)"""\n    key = (data_dir, fake)\n    if key in _FSDD: return _FSDD[key]\n    if fake:\n        g = torch.Generator().manual_seed(0); n = 600\n        out = (torch.randn(n, T_FS, NMEL, generator=g), torch.randint(0, 10, (n,), generator=g), torch.randint(0, 6, (n,), generator=g),\n               torch.randint(0, 50, (n,), generator=g), \'FAKE features for smoke tests\', 6)\n        _FSDD[key] = out; return out\n    import wave, zipfile\n    rec = os.path.join(data_dir, \'fsdd\', \'recordings\')\n    if not os.path.isdir(rec) or len([f for f in os.listdir(rec) if f.endswith(\'.wav\')]) < 3000:\n        zp = os.path.join(data_dir, f\'fsdd_{FSDD_TAG}.zip\'); urllib.request.urlretrieve(FSDD_URL, zp); os.makedirs(rec, exist_ok=True)\n        with zipfile.ZipFile(zp) as z:\n            for n in z.namelist():\n                if \'/recordings/\' in n and n.endswith(\'.wav\'): open(os.path.join(rec, os.path.basename(n)), \'wb\').write(z.read(n))\n    files = sorted(f for f in os.listdir(rec) if f.endswith(\'.wav\')); h = hashlib.sha256()\n    for f in files: h.update(f.encode()); h.update(open(os.path.join(rec, f), \'rb\').read())\n    if h.hexdigest() != FSDD_SHA: raise RuntimeError(f\'FSDD recordings in {rec} are not those of {FSDD_TAG} (sha256 differs)\')\n    speakers = sorted({f.split(\'_\')[1] for f in files}); fb, win = mel_filterbank(), torch.hann_window(WIN)\n    X, dg, sp, ix, nreal = [], [], [], [], []\n    for f in files:\n        with wave.open(os.path.join(rec, f)) as w: a = np.frombuffer(w.readframes(w.getnframes()), dtype=\'<i2\').astype(np.float32) / 32768\n        nreal.append(min(T_FS, max(1, 1 + (len(a) - NFFT) // HOP)))\n        a = torch.tensor(np.pad(a[:N_FS], (0, max(0, N_FS - len(a)))))                       # silence after the word, or cut at 0.854 s\n        S = torch.stft(a, NFFT, hop_length=HOP, win_length=WIN, window=win, center=False, return_complex=True).abs() ** 2\n        X.append(torch.log(fb @ S + FLOOR).T); d, s, i = f[:-4].split(\'_\'); dg.append(int(d)); sp.append(speakers.index(s)); ix.append(int(i))\n    X, dg, sp, ix = torch.stack(X), torch.tensor(dg), torch.tensor(sp), torch.tensor(ix)\n    tr = ix >= 5; real = torch.arange(T_FS)[None, :] < torch.tensor(nreal)[:, None]           # statistics from real training frames\n    fr = X[tr][real[tr]]; X = (X - fr.mean(0)) / (fr.std(0) + 1e-6)\n    info = dict(source=FSDD_URL, tag=FSDD_TAG, recordings_sha256=FSDD_SHA, clips=len(files), speakers=speakers, license=\'CC BY-SA 4.0\',\n                split=\'recordings 0-4 of each speaker and digit = test (the official split), 5-49 = train\',\n                features=f\'{NMEL}-band log-mel (log(E + {FLOOR})), {WIN / SR * 1000:.0f} ms Hann window, {HOP / SR * 1000:.0f} ms hop, \'\n                         f\'n_fft {NFFT}, {T_FS} frames (0.854 s; longer clips cut, shorter padded with silence), standardised per band\',\n                clips_cut=int((torch.tensor(nreal) >= T_FS).sum()))\n    out = (X, dg, sp, ix, info, len(speakers)); _FSDD[key] = out; return out\n\nclass FSDD(Task):\n    """spoken digit (label \'digit\', 10 classes) or speaker identity (label \'speaker\'), read from the last state"""\n    BACK = 4\n    def __init__(self, label): self.label, self.name, self.primary = label, f\'fsdd_{label}\', \'test_acc_clean\'\n    def load(self, data_dir, fake=False):\n        X, dg, sp, ix, info, n_spk = fsdd_data(data_dir, fake); y = dg if self.label == \'digit\' else sp\n        self.n_cls = 10 if self.label == \'digit\' else n_spk; tr = ix >= 5\n        self.Xtr, self.ytr, self.Xte, self.yte = X[tr], y[tr], X[~tr], y[~tr]\n        return {\'fsdd\': info}\n    def to(self, dev): self.Xtr_d, self.ytr_d, self.Xte_d, self.yte_d = self.Xtr.to(dev), self.ytr.to(dev), self.Xte.to(dev), self.yte.to(dev); return self\n    def model(self, width, act): return SeqNet(NMEL, width, self.n_cls, act, n_retro=NMEL)\n    def train_loss(self, m, g, gn, cfg, dev):\n        i = torch.randint(0, len(self.ytr), (cfg[\'batch\'],), generator=g).to(dev)\n        return _seq_loss(m, self.Xtr_d[i], self.ytr_d[i], lambda m, H, y: F.cross_entropy(m.op(H[:, -1]), y), {**cfg, \'_gn\': gn}, self.BACK)\n    def evaluate(self, m, cfg, dev):\n        out = {}\n        with torch.no_grad():\n            for tag, nz in NOISES:\n                H = m(self.Xte_d, noise=nz, g=torch.Generator(device=dev).manual_seed(4249)) if nz else m(self.Xte_d)\n                out[f\'test_acc_{tag}\'] = (m.op(H[:, -1]).argmax(1) == self.yte_d).float().mean().item()\n                if tag != \'n10\': out[f\'retro_r2_{tag}\'] = _retro_r2(m, H, self.Xte_d, self.BACK)\n        return out\n    def census_forward(self, m, dev): m(self.Xte_d[:256])\n\n# ---------------------------------------------------------------- Lorenz-63 (physics)\nLZ_T, LZ_DT, LZ_SUB, LZ_BURN, LZ_OBS = 64, 0.01, 10, 300, 0.05     # 64 observed states, 0.1 time units apart, after 3 units\nLZ_SHIFT, LZ_SCALE = torch.tensor([0., 0., 25.]), 10.0             # observed as (x, y, z - 25) / 10\n\ndef lorenz_bank(n, seed):\n    """n episodes, each with its own sigma, rho, beta (+-20 % around 10, 28, 8/3); RK4 at dt 0.01.\n    returns noisy observations (n, 65, 3), clean states (n, 65, 3), parameters (n, 3)"""\n    g = torch.Generator().manual_seed(seed); u = lambda: 0.8 + 0.4 * torch.rand(n, generator=g)\n    sig, rho, beta = 10 * u(), 28 * u(), 8 / 3 * u()\n    s = torch.randn(n, 3, generator=g) * 5 + LZ_SHIFT\n    def f(s):\n        x, y, z = s.unbind(1); return torch.stack([sig * (y - x), x * (rho - z) - y, x * y - beta * z], 1)\n    def rk4(s):\n        k1 = f(s); k2 = f(s + 0.5 * LZ_DT * k1); k3 = f(s + 0.5 * LZ_DT * k2); k4 = f(s + LZ_DT * k3)\n        return s + LZ_DT / 6 * (k1 + 2 * k2 + 2 * k3 + k4)\n    for _ in range(LZ_BURN): s = rk4(s)\n    traj = []\n    for _ in range(LZ_T + 1):\n        traj.append(s)\n        for _ in range(LZ_SUB): s = rk4(s)\n    traj = (torch.stack(traj, 1) - LZ_SHIFT) / LZ_SCALE\n    return traj + LZ_OBS * torch.randn(traj.shape, generator=g), traj, torch.stack([sig, rho, beta], 1)\n\nclass Lorenz(Task):\n    """from the noisy observations up to t, predict the clean state at t+1 (all t); cause: recover the clean state at t-4"""\n    name, primary, BACK = \'lorenz\', \'next_r2_clean\', 4\n    def load(self, data_dir, fake=False):\n        n_tr, n_te = (2000, 500) if fake else (50_000, 2_000)\n        self.Otr, self.Ctr, _ = lorenz_bank(n_tr, 11); self.Ote, self.Cte, _ = lorenz_bank(n_te, 12)\n        return {\'lorenz\': dict(source=\'synthetic Lorenz-63, generated at load\', train_episodes=n_tr, test_episodes=n_te,\n                               parameters=\'sigma, rho, beta each drawn per episode within +-20 % of (10, 28, 8/3)\',\n                               integration=f\'RK4, dt {LZ_DT}, {LZ_BURN} burn-in steps, observed every {LZ_SUB} steps, {LZ_T + 1} states\',\n                               observation=f\'(x, y, z - 25) / 10 + N(0, {LZ_OBS}^2)\', seeds=\'train 11, test 12\')}\n    def to(self, dev): self.Otr_d, self.Ctr_d, self.Ote_d, self.Cte_d = self.Otr.to(dev), self.Ctr.to(dev), self.Ote.to(dev), self.Cte.to(dev); return self\n    def model(self, width, act): return SeqNet(3, width, 3, act, n_retro=3)\n    def _r2(self, pred, tgt):\n        return (1 - ((pred - tgt) ** 2).sum((0, 1)) / ((tgt - tgt.mean((0, 1))) ** 2).sum((0, 1))).mean().item()\n    def train_loss(self, m, g, gn, cfg, dev):\n        i = torch.randint(0, len(self.Otr), (cfg[\'batch\'],), generator=g).to(dev); x = self.Otr_d[i, :LZ_T]; c = self.Ctr_d[i]\n        H = m(x, noise=cfg[\'train_noise\'], g=gn); use = cfg[\'loss\'] == \'cause\'\n        main = F.mse_loss(m.op(H), c[:, 1:]); hr = H[:, self.BACK:]\n        lo = F.mse_loss(m.retro(hr if use else hr.detach()), c[:, :LZ_T - self.BACK])\n        return main + (0.7 * lo if use else lo), dict(main=main, retro=lo)\n    def evaluate(self, m, cfg, dev):\n        out = {}; x, c = self.Ote_d[:, :LZ_T], self.Cte_d\n        with torch.no_grad():\n            for tag, nz in NOISES:\n                H = m(x, noise=nz, g=torch.Generator(device=dev).manual_seed(4249)) if nz else m(x)\n                out[f\'next_r2_{tag}\'] = self._r2(m.op(H)[:, self.BACK:], c[:, 1 + self.BACK:])        # from t = 4 on\n                if tag != \'n10\': out[f\'retro_r2_{tag}\'] = self._r2(m.retro(H[:, self.BACK:]), c[:, :LZ_T - self.BACK])\n            out[\'persistence_r2\'] = self._r2(x[:, self.BACK:], c[:, 1 + self.BACK:])               # baseline: next = current\n        return out\n    def census_forward(self, m, dev): m(self.Ote_d[:256, :LZ_T])\n\n# ---------------------------------------------------------------- MNIST as 28 rows (vision on the same SeqNet)\nclass MNISTRows(MNIST):\n    name, seq, losses, primary, BACK = \'mnist_rows\', True, (\'cause\', \'trad\'), \'test_acc_clean\', 4\n    def width_candidates(self): return Task.width_candidates(self)\n    def to(self, dev):\n        super().to(dev); self.Rtr_d, self.Rte_d = self.Xtr_d[:, 0], self.Xte_d[:, 0]; return self\n    def model(self, width, act): return SeqNet(28, width, 10, act, n_retro=28)\n    def train_loss(self, m, g, gn, cfg, dev):\n        i = torch.randint(0, len(self.ytr), (cfg[\'batch\'],), generator=g).to(dev)\n        return _seq_loss(m, self.Rtr_d[i], self.ytr_d[i], lambda m, H, y: F.cross_entropy(m.op(H[:, -1]), y), {**cfg, \'_gn\': gn}, self.BACK)\n    def evaluate(self, m, cfg, dev):\n        out = {}\n        with torch.no_grad():\n            for tag, nz in NOISES:\n                g = torch.Generator(device=dev).manual_seed(4249); ok = 0\n                for i in range(0, len(self.yte), 1000):\n                    x = self.Rte_d[i:i + 1000]; H = m(x, noise=nz, g=g) if nz else m(x)\n                    ok += (m.op(H[:, -1]).argmax(1) == self.yte_d[i:i + 1000]).sum().item()\n                    if i == 0 and tag != \'n10\': out[f\'retro_r2_{tag}\'] = _retro_r2(m, H, x, self.BACK)\n                out[f\'test_acc_{tag}\'] = ok / len(self.yte)\n        return out\n    def census_forward(self, m, dev): m(self.Rte_d[:256])\n\ndef solve_width(task, act, target, cache={}):\n    """width whose parameter count is closest to target (frozen shape parameters count too)"""\n    key = (task.name, getattr(task, \'V\', None), act, target)\n    if key not in cache:\n        best = None\n        for w in task.width_candidates():\n            n = sum(p.numel() for p in task.model(w, act).parameters())\n            if best is None or abs(n - target) < abs(best[1] - target): best = (w, n)\n            if n > 1.5 * target: break\n        cache[key] = best\n    return cache[key]\n')

open('agrnu_code/train.py', 'w').write('"""train.py: one run of the grid, in the morph_runs layout (checkpoints and census at 0, 10, 25, 50, 75, 100 % of training;\n75 % from v7, 19 Dec 2026: runs finished before then have no 75 % checkpoint)."""\nimport math, time, torch, torch.nn as nn\nimport morph_runs as M, agrnu_core as AC\n\nCKPT_FRACS = (0.0, 0.1, 0.25, 0.5, 0.75, 1.0)\n\ndef cosine(step, steps, lr0, lr1): return lr1 + 0.5 * (lr0 - lr1) * (1 + math.cos(math.pi * step / steps))\n\ndef run_one(root, task, cfg, code_hash, dev, log_every=50):\n    run = M.Run(root, cfg, code_hash)\n    if run.is_done(): return \'skipped\', None\n    run.start(); t0 = time.time(); torch.manual_seed(cfg[\'seed\'])\n    m = task.model(cfg[\'width\'], cfg[\'act\']).to(dev)\n    sid = {id(p) for p in AC.shape_params(m)}; shape_p = [p for p in AC.shape_params(m) if p.requires_grad]\n    groups = [dict(params=[p for p in m.parameters() if id(p) not in sid], lr=cfg[\'lr_net\'], lr0=cfg[\'lr_net\'], lr1=cfg[\'lr_net\'] * cfg[\'lr_net_end_frac\'])]\n    if shape_p: groups.append(dict(params=shape_p, lr=cfg[\'lr_shape\'], lr0=cfg[\'lr_shape\'], lr1=cfg[\'lr_shape_end\']))\n    opt = torch.optim.Adam(groups)\n    g = torch.Generator().manual_seed(100 + cfg[\'seed\']); gn = torch.Generator(device=dev).manual_seed(200 + cfg[\'seed\'])\n    steps = cfg[\'steps\']; ck = sorted({int(round(f * steps)) for f in CKPT_FRACS}); census = []; diverged = None\n    for step in range(steps + 1):\n        if step in ck: census += run.checkpoint(m, step, task.units(m, dev), final=(step == steps))\n        if step == steps: break\n        for gr in opt.param_groups: gr[\'lr\'] = cosine(step, steps, gr[\'lr0\'], gr[\'lr1\'])\n        loss, logs = task.train_loss(m, g, gn, cfg, dev)\n        opt.zero_grad(set_to_none=True); loss.backward(); gnorm = nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()\n        if step % log_every == 0 or step == steps - 1:\n            lv = loss.item()\n            run.log(step, loss=lv, grad_norm=float(gnorm), lr_net=opt.param_groups[0][\'lr\'], **{k: float(v.detach()) if torch.is_tensor(v) else float(v) for k, v in logs.items()})\n            if not math.isfinite(lv):                             # diverged: keep the state, stop training, still evaluate\n                diverged = step; census += run.checkpoint(m, step, task.units(m, dev), final=True); break\n    m.eval(); ev = task.evaluate(m, cfg, dev); ev.update(train_seconds=time.time() - t0, n_params=AC.n_params(m), diverged_at_step=diverged)\n    run.finish(ev, census)\n    return \'trained\', ev\n')

open('agrnu_code/grid_worker.py', 'w').write('"""grid_worker.py (v7.1, 19 Dec 2026): one worker process of the parallel CPU grid.\n\nThe grid (step 5b) starts it with its own CPUs and torch threads. It loads every task\'s data once, then reads one job per\nline on stdin and answers one line on stdout (JSON after \'@@\'):\n  {"kind": "run", "cfg": {...}}                 train one run with train.run_one; an error writes the run\'s FAILED file\n  {"kind": "time", "cfgs": [...], "n": k}      seconds per training step of each config (timing only, nothing is saved)\n  {"kind": "config", "cpus": [...], "threads": n}\n  {"kind": "quit"}\nJobs are read in the main thread, and only between jobs: on Windows a thread blocked reading a pipe makes every DLL that\nloads meanwhile hang in its start-up (torch loads dozens), so v7.0, which read in a background thread, hung in `import torch`.\nA watchdog thread waits on the grid\'s process instead and ends the worker the moment the grid ends; a run it was training\nthen has no DONE file and is redone at the next start. Everything else it prints goes to its own log file, with each start-up\nstage, and with a traceback of every thread if the start-up is still going after 5 minutes."""\nimport argparse, faulthandler, json, os, sys, threading, time, traceback\n\nap = argparse.ArgumentParser()\nfor a in (\'--root\', \'--data\', \'--code-hash\', \'--tasks\', \'--log\'): ap.add_argument(a)\nap.add_argument(\'--cpus\', default=\'\')\nap.add_argument(\'--threads\', type=int, default=1)\nap.add_argument(\'--k\', type=int, default=0)\nap.add_argument(\'--parent\', type=int, default=0)\nap.add_argument(\'--smoke\', action=\'store_true\')\nap.add_argument(\'--low-priority\', action=\'store_true\')\nA = ap.parse_args()\n_pipe = sys.stdout                                              # answers to the grid, and nothing else\n_log = open(A.log, \'a\', encoding=\'utf-8\', buffering=1) if A.log else sys.stderr\nsys.stdout = sys.stderr = _log\nfaulthandler.enable(_log); faulthandler.dump_traceback_later(300, repeat=True, file=_log)\n\n\ndef say(*a):\n    print(time.strftime(\'%Y-%m-%d %H:%M:%S\'), f\'worker {A.k}:\', *a, flush=True)\n\n\ndef answer(**d):\n    _pipe.write(\'@@\' + json.dumps(d) + \'\\n\'); _pipe.flush()\n\n\ndef pin(cpus, low=False):\n    """keep this process on the given logical CPUs (and below-normal priority); returns True if it worked"""\n    try:\n        try:\n            import psutil\n            p = psutil.Process(); p.cpu_affinity(list(cpus))\n            if low: p.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if os.name == \'nt\' else 5)\n            return True\n        except ImportError:\n            pass\n        if os.name == \'nt\':\n            import ctypes; k = ctypes.windll.kernel32\n            k.GetCurrentProcess.restype = ctypes.c_void_p\n            k.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]; k.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]\n            h = k.GetCurrentProcess()\n            if not k.SetProcessAffinityMask(h, sum(1 << c for c in cpus)): raise OSError(f\'SetProcessAffinityMask error {k.GetLastError()}\')\n            if low: k.SetPriorityClass(h, 0x00004000)\n        else:\n            os.sched_setaffinity(0, list(cpus))\n            if low: os.nice(5)\n        return True\n    except Exception as e:\n        print(\'could not pin to\', cpus, \':\', e, flush=True); return False\n\n\ndef rss_bytes():\n    try:\n        import psutil; return psutil.Process().memory_info().rss\n    except ImportError:\n        try:\n            for line in open(\'/proc/self/status\'):\n                if line.startswith(\'VmRSS:\'): return int(line.split()[1]) * 1024\n        except OSError:\n            pass\n    return None\n\n\ndef watch_parent(pid):\n    """end this worker as soon as the grid process ends (a process handle, not a pipe, so DLL loads are not held up)"""\n    if not pid: return\n    if os.name == \'nt\':\n        import ctypes; k = ctypes.windll.kernel32\n        k.OpenProcess.restype = ctypes.c_void_p; k.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]\n        k.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_uint32]\n        h = k.OpenProcess(0x00100000, False, pid)                     # SYNCHRONIZE\n        if not h: say(\'cannot watch the grid process\', pid, \'error\', k.GetLastError()); return\n        def wait(): k.WaitForSingleObject(h, 0xFFFFFFFF); os._exit(0)\n    else:\n        def wait():\n            while os.getppid() == pid: time.sleep(2)\n            os._exit(0)\n    threading.Thread(target=wait, daemon=True).start()\n\n\nsay(\'start, pid\', os.getpid(), \'grid pid\', A.parent)\nwatch_parent(A.parent)\ncpus = [int(c) for c in A.cpus.split(\',\') if c != \'\']\npinned = pin(cpus, A.low_priority) if cpus else False\nsay(\'pinned to\', cpus, pinned)\nimport torch\ntorch.set_num_threads(A.threads)\nsay(\'torch\', torch.__version__, \'imported,\', torch.get_num_threads(), \'threads\')\nimport morph_runs as M, tasks as TK, train as TR\nsay(\'grid code imported\')\nt0 = time.time()\nTASKS = {k: getattr(TK, cls)(*args) for k, (cls, args) in json.loads(A.tasks).items()}\nfor name, t in TASKS.items():\n    t.load(A.data, fake=A.smoke)\n    if hasattr(t, \'to\'): t.to(\'cpu\')\n    say(\'data loaded:\', name, f\'({time.time() - t0:.0f} s)\')\nfaulthandler.cancel_dump_traceback_later()\nanswer(kind=\'ready\', k=A.k, pid=os.getpid(), cpus=cpus, pinned=pinned, threads=torch.get_num_threads(),\n       load_seconds=time.time() - t0, rss=rss_bytes())\n\n\ndef time_steps(c, n):\n    t = TASKS[c[\'task\']]; torch.manual_seed(0); m = t.model(c[\'width\'], c[\'act\']); opt = torch.optim.Adam(m.parameters(), 1e-3)\n    g, gn = torch.Generator().manual_seed(0), torch.Generator().manual_seed(0)\n    for i in range(n + 2):\n        if i == 2: t1 = time.time()\n        loss, _ = t.train_loss(m, g, gn, c, \'cpu\'); opt.zero_grad(); loss.backward(); opt.step()\n    return (time.time() - t1) / n\n\n\nwhile True:\n    line = sys.stdin.readline()                                       # main thread, between jobs only (see the top)\n    if not line: say(\'the grid closed the pipe: exiting\'); break\n    if not line.strip(): continue\n    job = json.loads(line); kind = job.get(\'kind\')\n    if kind == \'quit\':\n        say(\'quit\'); answer(kind=\'quit\', k=A.k); break\n    if kind == \'config\':\n        cpus = list(job[\'cpus\']); pinned = pin(cpus, A.low_priority); torch.set_num_threads(int(job[\'threads\']))\n        say(\'config: cpus\', cpus, \'threads\', torch.get_num_threads())\n        answer(kind=\'config\', k=A.k, cpus=cpus, pinned=pinned, threads=torch.get_num_threads()); continue\n    if kind == \'time\':\n        t1 = time.time(); s = [time_steps(c, int(job.get(\'n\', 6))) for c in job[\'cfgs\']]\n        answer(kind=\'time\', k=A.k, s_per_step=s, seconds=time.time() - t1, rss=rss_bytes()); continue\n    if kind == \'run\':\n        c = dict(job[\'cfg\']); c[\'threads\'] = torch.get_num_threads(); c[\'worker_cpus\'] = cpus; t1 = time.time()\n        say(\'run\', M.rel(c))\n        try:\n            st, ev = TR.run_one(A.root, TASKS[c[\'task\']], c, A.code_hash, \'cpu\')\n            answer(kind=\'run\', k=A.k, rel=M.rel(c), status=st, ev=ev, seconds=time.time() - t1)\n        except Exception:\n            tb = traceback.format_exc(); print(tb, flush=True)\n            try: M.Run(A.root, c, A.code_hash).fail(tb)\n            except Exception: pass\n            answer(kind=\'run\', k=A.k, rel=M.rel(c), status=\'failed\', error=tb[-1500:], seconds=time.time() - t1)\n        continue\n    answer(kind=\'error\', k=A.k, error=f\'unknown job {kind!r}\')\n')

# 2. Load the code, snapshot it, download the data
import importlib, numpy as np, pandas as pd
import agrnu_core as AC, agrnu_census as G, morph_runs as M, tasks as TK, train as TR
for mod in (AC, G, M, TK, TR): importlib.reload(mod)
M.init_root(ROOT)
CODE_FILES = sorted(os.path.join('agrnu_code', f) for f in os.listdir('agrnu_code') if f.endswith('.py'))
CODE_HASH = M.snapshot_code(ROOT, CODE_FILES); M.session_env(ROOT)
DATA = os.path.join(ROOT, 'data'); os.makedirs(DATA, exist_ok=True)
TASK_SPECS = dict(fourwave=('FourWave', []), charlm=('CharLM', []), fsdd_digit=('FSDD', ['digit']), fsdd_speaker=('FSDD', ['speaker']),
                  lorenz=('Lorenz', []), mnist_rows=('MNISTRows', []))         # v6: procedure and the MNIST CNN are not in the grid
TASKS = {k: getattr(TK, cls)(*args) for k, (cls, args) in TASK_SPECS.items()}   # v7: the parallel workers build the same tasks
datasets = {}
for t in TASKS.values(): datasets.update(t.load(DATA, fake=SMOKE))
json.dump(datasets, open(os.path.join(DATA, 'DATASETS.json'), 'w'), indent=1)
print('code', CODE_HASH); print(json.dumps(datasets, indent=1)[:2000])

# 3. The grid
SEEDS = (0,) if SMOKE else (0, 1, 2, 3, 4)
ACTS = AC.ACTS
STEPS = dict(fourwave=1500, charlm=3000, fsdd_digit=1500, fsdd_speaker=1500, lorenz=1500, mnist_rows=2344)   # mnist_rows: 2.5 epochs
BATCH = {k: 64 for k in STEPS}
if SMOKE: STEPS = {k: 8 for k in STEPS}
LR_SHAPE, LR_SHAPE_END, LR_NET_END_FRAC = 1.5e-3, 3e-5, 0.01
LR_GRID, LR_DEFAULT, PRACTICE_SEED, PRACTICE_FRAC = (1e-3, 3e-3, 1e-2), 3e-3, 99, 0.25
TRAIN_NOISE, RETRO_K = 0.05, 10
MAIN_LOSS = {k: 'cause' for k in STEPS}
TIER_CAPS = (20_000, 100_000)       # tier 1: sizes up to 20K; tier 2: up to 100K. The grid stops and asks before each new tier
BEST_LR_PATH = os.path.join(ROOT, 'practice', 'best_lr_v4.json')

def cfg_for(task, act, size, loss, seed, lr_net, block, steps=None):
    t = TASKS[task]; w, n = TK.solve_width(t, act, size)
    c = dict(block=block, task=task, act=act, size=size, loss=loss, seed=seed, width=w, steps=steps or STEPS[task],
             batch=BATCH[task], lr_net=lr_net, lr_net_end_frac=LR_NET_END_FRAC, lr_shape=LR_SHAPE, lr_shape_end=LR_SHAPE_END,
             train_noise=TRAIN_NOISE if t.seq else 0.0, retro_K=RETRO_K if task == 'fourwave' else 0)
    if task == 'fourwave': c['fw_fit'] = 'xfit_l1'            # v6.1: held-out future term within the batch, ridge lam 1 (run id)
    return c

def tier_of(c): return next(i for i, cap in enumerate(TIER_CAPS, 1) if c['size'] <= cap)

def build_grid(best_lr):
    lr = lambda task, act: best_lr.get(f'{task}|{act}', LR_DEFAULT); out = []
    def add(block, tasks_, acts, sizes, losses=None):
        for task in tasks_:
            for act in acts:
                for size in sizes:
                    for loss in (losses or [MAIN_LOSS[task]]):
                        for seed in SEEDS: out.append(cfg_for(task, act, size, loss, seed, lr(task, act), block))
    loss_tasks = ('charlm', 'fsdd_digit', 'lorenz', 'fourwave'); size_tasks = loss_tasks + ('mnist_rows',)
    add('main', tuple(STEPS), ACTS, (50_000,))                                       # modality and task axes
    add('loss', loss_tasks, ('agrnu', 'agrnu_frozen', 'gelu'), (50_000,), ['trad'])  # loss axis
    add('size', size_tasks, ('agrnu',), (5_000, 10_000, 20_000, 100_000))            # size axis (parameter efficiency)
    add('size', size_tasks, ('gelu',), (10_000, 20_000, 100_000))
    order = {'main': 0, 'loss': 1, 'size': 2}                                        # small sizes first, then seed by seed
    out = sorted(out, key=lambda c: (tier_of(c), c['size'], c['seed'], order[c['block']], c['task'], c['act'], c['loss']))
    if SMOKE:
        seen = set(); out = [c for c in out if (c['block'], c['task']) not in seen and not seen.add((c['block'], c['task']))]
    return out

g0 = build_grid({}); gdf = pd.DataFrame(g0); gdf['tier'] = [tier_of(c) for c in g0]
print(len(g0), 'runs:', gdf.block.value_counts().to_dict(), '| by size tier:', gdf.tier.value_counts().sort_index().to_dict())
print(gdf.groupby(['task', 'size', 'act']).width.first().unstack().to_string())

# 3b. Migrate v1 folder names
n1, n2 = M.migrate_v1(ROOT), M.migrate_v1(os.path.join(ROOT, 'practice'))
v1 = os.path.join(ROOT, 'practice', 'best_lr.json')
if os.path.exists(v1): os.replace(v1, os.path.join(ROOT, 'practice', 'best_lr_v1_not_compared.json'))
print(f'renamed {n1} grid runs and {n2} practice runs')

# 4. Pilot timing and device choice
PILOT = os.path.join(ROOT, 'env', 'pilot_timing.json')                      # the first machine's pilot fixes the device per task
LOCAL = os.path.join(ROOT, 'env', f'pilot_timing_{platform.node()}.json')     # this machine's own timing, for estimates
def time_steps(task, act, size, dev, n=10):
    c = cfg_for(task, act, size, MAIN_LOSS[task], 0, LR_DEFAULT, 'pilot'); t = TASKS[task]
    if hasattr(t, 'to'): t.to(dev)
    torch.manual_seed(0); m = t.model(c['width'], act).to(dev); opt = torch.optim.Adam(m.parameters(), 1e-3)
    g, gn = torch.Generator().manual_seed(0), torch.Generator(device=dev).manual_seed(0)
    for i in range(n + 2):
        if i == 2:
            if dev == 'cuda': torch.cuda.synchronize()
            t0 = time.time()
        loss, _ = t.train_loss(m, g, gn, c, dev); opt.zero_grad(); loss.backward(); opt.step()
    if dev == 'cuda': torch.cuda.synchronize()
    return (time.time() - t0) / n
def measure(devs_for, tasks=None):
    out = []
    for task in (tasks or list(TASKS)):
        for act in ('agrnu', 'gelu'):
            for size in (5_000, 100_000):
                for dev in devs_for(task):
                    out.append(dict(task=task, act=act, size=size, device=dev, s_per_step=time_steps(task, act, size, dev))); print(out[-1], flush=True)
    return out
if not os.path.exists(PILOT):
    timing = measure(lambda task: ['cpu', 'cuda'] if CUDA else ['cpu'])
    dev_for = pd.DataFrame(timing).groupby(['task', 'device']).s_per_step.mean().unstack().idxmin(axis=1).to_dict()
    json.dump(dict(timing=timing, device_for=dev_for, machine=platform.node()), open(PILOT, 'w'), indent=1)
    json.dump(dict(timing=timing), open(LOCAL, 'w'), indent=1)
DEV_FIRST = json.load(open(PILOT))['device_for']
BOTH = lambda task: ['cpu', 'cuda'] if CUDA else ['cpu']
if DEVICE_PER_MACHINE:                                                       # time both devices here, take the faster per task
    old = json.load(open(LOCAL))['timing'] if os.path.exists(LOCAL) else []
    have = {(r['task'], r['device']) for r in old}
    missing = [t for t in TASKS if any((t, d) not in have for d in BOTH(t))]
    if missing:                                                              # v6: time the tasks this machine has not timed yet
        print('timing on this machine:', missing, flush=True)
        old = [r for r in old if r['task'] not in missing] + measure(BOTH, missing)
        json.dump(dict(timing=old, machine=platform.node()), open(LOCAL, 'w'), indent=1)
    tdf = pd.DataFrame(old); tdf = tdf[tdf.task.isin(list(TASKS))]
    DEV_FOR = tdf.groupby(['task', 'device']).s_per_step.mean().unstack().idxmin(axis=1).to_dict()
else:
    DEV_FOR = DEV_FIRST
    if any(d == 'cuda' for d in DEV_FOR.values()) and not CUDA:
        raise RuntimeError('the grid runs some tasks on the GPU, but PyTorch sees none here')
    if not os.path.exists(LOCAL):
        json.dump(dict(timing=measure(lambda task: [DEV_FOR[task]]), machine=platform.node()), open(LOCAL, 'w'), indent=1)
    tdf = pd.DataFrame(json.load(open(LOCAL))['timing'])
N_LOGICAL = len(CPUS) if CPUS else os.cpu_count()
THREADS_PATH = os.path.join(ROOT, 'env', f'threads_{platform.node()}_{N_LOGICAL}cpu.json')
if THREADS is None and os.path.exists(THREADS_PATH): THREADS = json.load(open(THREADS_PATH))['threads']
if THREADS is None:                                                          # one per physical core vs one per logical CPU
    cands, tt = sorted({max(1, N_LOGICAL // 2), N_LOGICAL}), {}
    cpu_tasks = [t for t in ('fourwave', 'charlm', 'lorenz') if DEV_FOR.get(t) == 'cpu']
    for n in cands:
        torch.set_num_threads(n); tt[n] = sum(time_steps(t, 'agrnu', 50_000, 'cpu') for t in cpu_tasks)
        print(f'{n} torch threads: {tt[n]:.3f} s per step (summed over {cpu_tasks})', flush=True)
    THREADS = min(tt, key=tt.get) if cpu_tasks else torch.get_num_threads()
    json.dump(dict(threads=THREADS, s_per_step=tt, cpus=CPUS, machine=platform.node()), open(THREADS_PATH, 'w'), indent=1)
torch.set_num_threads(THREADS); print('torch threads:', torch.get_num_threads())
for name, t in TASKS.items():
    if hasattr(t, 'to'): t.to(DEV_FOR[name])
print('device per task:', DEV_FOR, '(fastest on this machine)' if DEVICE_PER_MACHINE else '(first machine)', '| first machine:', DEV_FIRST)
print(tdf.pivot_table(index=['task', 'act', 'size'], columns='device', values='s_per_step').round(4).to_string())

def est_seconds(c):
    """training time of one run on this machine (log-linear in size between 5K and 100K), plus 15 % for evaluation and census"""
    a = 'gelu' if c['act'] in ('gelu', 'silu', 'mish') else 'agrnu'
    r = tdf[(tdf.task == c['task']) & (tdf.act == a) & (tdf.device == DEV_FOR[c['task']])].set_index('size').s_per_step
    f = (np.log(c['size']) - np.log(5_000)) / (np.log(100_000) - np.log(5_000))
    return 1.15 * c['steps'] * float(np.exp((1 - f) * np.log(r[5_000]) + f * np.log(r[100_000])))
print(f"whole grid on this machine: about {sum(map(est_seconds, build_grid({}))) / 3600:.1f} h", '| by size tier:',
      {k: f"{sum(est_seconds(c) for c in build_grid({}) if tier_of(c) == k) / 3600:.1f} h" for k in range(1, len(TIER_CAPS) + 1)})

# 5. Learning-rate check
PR = os.path.join(ROOT, 'practice')
if not os.path.exists(BEST_LR_PATH):
    if ONLY_DEVICE is not None: raise SystemExit('run the learning-rate check in one notebook (ONLY_DEVICE = None) before starting a second copy')
    M.init_root(PR); res = []
    for task in TASKS:
        for act in ACTS:
            for lr in LR_GRID:
                c = cfg_for(task, act, 50_000, MAIN_LOSS[task], PRACTICE_SEED, lr, 'practice', steps=max(2, int(STEPS[task] * PRACTICE_FRAC)))
                c['device'], c['machine'], c['threads'] = DEV_FOR[task], platform.node(), torch.get_num_threads()
                if os.path.exists(STOP_FILE): raise SystemExit('STOP file found: stopping before the next practice run')
                if not M.Run(PR, c, CODE_HASH).is_done() and time_left() < est_seconds(c):
                    raise SystemExit('session budget reached during the learning-rate check: run the notebook again to continue')
                TR.run_one(PR, TASKS[task], c, CODE_HASH, c['device'])
                ev = json.load(open(os.path.join(PR, 'runs', M.rel(c), 'eval.json')))
                res.append(dict(task=task, act=act, lr=lr, metric=ev[TASKS[task].primary])); print(res[-1], flush=True)
    df = pd.DataFrame(res); df.to_csv(os.path.join(PR, 'lr_check_v4.csv'), index=False)
    best = df.loc[df.groupby(['task', 'act']).metric.idxmax()]
    json.dump({f'{r.task}|{r.act}': float(r.lr) for r in best.itertuples()}, open(BEST_LR_PATH, 'w'), indent=1)
best_lr = json.load(open(BEST_LR_PATH))
lc = os.path.join(PR, 'lr_check_v4.csv')
if os.path.exists(lc): print(pd.read_csv(lc).pivot_table(index=['task', 'act'], columns='lr', values='metric').round(3).to_string())
print(pd.Series(best_lr).to_string())

# 5b. Parallel CPU workers (v7.1)
import subprocess, threading, queue, traceback
WORKER_PY = os.path.abspath(os.path.join('agrnu_code', 'grid_worker.py'))
WLOG = os.path.join(os.path.dirname(os.path.abspath(ROOT)), 'worker_logs' + ('_smoke' if SMOKE else ''))
LAYOUT_PATH = os.path.join(ROOT, 'env', f'layout_{platform.node()}_{N_LOGICAL}cpu.json')
CPU_LIST = CPUS or list(range(os.cpu_count()))
INBOX = queue.Queue()                                   # (worker, answer); (worker, None) when a worker has ended
POOL, SPEEDUP, LAYOUT = [], 1.0, None

def ram():
    """(total, available) bytes of memory, or (None, None)"""
    try:
        import psutil; v = psutil.virtual_memory(); return v.total, v.available
    except ImportError:
        pass
    try:
        info = {l.split(':')[0]: int(l.split()[1]) * 1024 for l in open('/proc/meminfo')}; return info['MemTotal'], info['MemAvailable']
    except Exception:
        return None, None

def _pyexe():
    exe = sys.executable
    if os.name == 'nt' and os.path.basename(exe).lower() == 'pythonw.exe':           # console python, started with no window
        alt = os.path.join(os.path.dirname(exe), 'python.exe')
        if os.path.exists(alt): return alt
    return exe

class Worker:
    """one worker process (agrnu_code/grid_worker.py) on its own CPUs; it answers through INBOX"""
    def __init__(self, k, cpus, threads):
        self.k, self.cpus, self.threads = k, list(cpus), int(threads)
        os.makedirs(WLOG, exist_ok=True); log = os.path.join(WLOG, f'worker{k}.txt'); self.err = open(log, 'a', encoding='utf-8')
        args = [_pyexe(), '-u', WORKER_PY, '--k', str(k), '--root', os.path.abspath(ROOT), '--data', os.path.abspath(DATA),
                '--code-hash', CODE_HASH, '--tasks', json.dumps(TASK_SPECS), '--cpus', ','.join(map(str, self.cpus)),
                '--threads', str(self.threads), '--log', log, '--parent', str(os.getpid())] + ['--smoke'] * SMOKE + ['--low-priority'] * bool(LOW_PRIORITY and not IN_COLAB)
        self.p = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.err, text=True, encoding='utf-8',
                                  bufsize=1, creationflags=0x08000000 if os.name == 'nt' else 0)       # CREATE_NO_WINDOW
        threading.Thread(target=self._read, daemon=True).start()
    def _read(self):
        for line in self.p.stdout:
            if line.startswith('@@'): INBOX.put((self, json.loads(line[2:])))
        INBOX.put((self, None))
    def send(self, **job):
        try: self.p.stdin.write(json.dumps(job) + '\n'); self.p.stdin.flush(); return True
        except (OSError, ValueError): return False
    def stop(self):
        self.send(kind='quit')
        try: self.p.wait(60)
        except subprocess.TimeoutExpired: self.p.kill()

def answers(ws, kind, timeout=3600):
    """one answer of this kind from each worker in ws, within timeout seconds in all; None for a worker that ended or did not
    answer in time (that one is ended). Only while no runs are out."""
    got, end = {}, time.time() + timeout
    while len(got) < len(ws):
        try: w, msg = INBOX.get(timeout=max(0.1, end - time.time()))
        except queue.Empty: break
        if w in ws and w not in got and (msg is None or msg.get('kind') == kind): got[w] = msg
    for w in ws:
        if w not in got:
            print(f'worker {w.k} gave no {kind} answer within {timeout / 60:.0f} min: ending it (its log: {WLOG})', flush=True)
            got[w] = None; w.p.kill()
    return got

def kill_leftovers():
    """end worker processes of this folder left from an earlier grid session (the grid lock is ours: no live grid owns them)"""
    try: import psutil
    except ImportError: return
    me = os.path.abspath(ROOT)
    for p in psutil.process_iter(['pid', 'cmdline']):
        cl = [str(x) for x in (p.info.get('cmdline') or [])]
        if any(x.endswith('grid_worker.py') for x in cl) and me in cl:
            try: p.kill(); print('ended a leftover worker process from an earlier session, pid', p.pid, flush=True)
            except psutil.Error: pass

def chunks(n, t): return [CPU_LIST[j * t:(j + 1) * t] for j in range(n)]

def configure(ws, layout):
    n, t = layout
    for w, cp in zip(ws[:n], chunks(n, t)): w.cpus, w.threads = cp, t; w.send(kind='config', cpus=cp, threads=t)
    return answers(ws[:n], 'config')

def started(ws, timeout=900):
    got = answers(ws, 'ready', timeout); dead = [w.k for w in ws if got[w] is None]
    if dead: print('workers that did not start (see', WLOG, '):', dead, flush=True)
    return [w for w in ws if got[w] is not None], got

def setup_pool():
    """start the workers, time the layouts if needed, and return (workers, layout, speed-up)"""
    global POOL, LAYOUT, SPEEDUP
    saved = json.load(open(LAYOUT_PATH)) if os.path.exists(LAYOUT_PATH) else None
    first = Worker(0, CPU_LIST, THREADS); ok, got = started([first])
    if not ok: raise RuntimeError(f'the first worker did not start: see {WLOG}')
    rss = got[first].get('rss') or 1.0e9; total, avail = ram()
    fit = 1 + int(max(0.0, avail - RAM_RESERVE_GB * 1e9) // (1.15 * rss)) if avail else len(CPU_LIST)
    print(f"worker 0 ready: {got[first]['load_seconds']:.0f} s to load the data, {rss / 1e9:.2f} GB each | memory "
          f"{(total or 0) / 1e9:.1f} GB, {(avail or 0) / 1e9:.1f} GB free: room for {fit} workers", flush=True)
    if isinstance(WORKERS, (tuple, list)): LAYOUT = (int(WORKERS[0]), int(WORKERS[1]))
    elif saved: LAYOUT, SPEEDUP = tuple(saved['layout']), float(saved.get('speedup', 1.0))
    if LAYOUT is None:                                  # time the layouts once, on real 50K steps of three tasks
        n_cpu = len(CPU_LIST)
        cands = [(1, THREADS)] + sorted({(n_cpu // t, t) for t in (1, 2, 3, 5) if n_cpu // t >= 2}, reverse=True)
        cands = [c for c in dict.fromkeys(cands) if c[0] <= fit]
        need = max(c[0] for c in cands)
        more, _ = started([Worker(k, cp, max(1, n_cpu // need)) for k, cp in enumerate(chunks(need, max(1, n_cpu // need))[1:], 1)])
        POOL = [first] + more
        bench = [cfg_for(t_, a_, 50_000, MAIN_LOSS[t_], 0, LR_DEFAULT, 'pilot') for t_, a_ in
                 (('charlm', 'agrnu'), ('fsdd_digit', 'agrnu'), ('lorenz', 'gelu')) if t_ in TASKS]
        res = {}
        for lay in cands:
            if lay[0] > len(POOL): continue
            configure(POOL, lay); t1 = time.time()
            for w in POOL[:lay[0]]: w.send(kind='time', cfgs=bench, n=2 if SMOKE else 6)
            got = answers(POOL[:lay[0]], 'time'); wall = time.time() - t1
            if any(m is None for m in got.values()): print('a worker ended while timing', lay, flush=True); continue
            res[lay] = dict(wall_seconds=wall, throughput=lay[0] / wall,
                            s_per_step=[[round(s, 4) for s in got[w]['s_per_step']] for w in POOL[:lay[0]]])
            print(f'layout {lay[0]} workers x {lay[1]} threads: {wall:.1f} s for the same steps in each worker', flush=True)
        base = res[cands[0]]['throughput']
        for lay in res: res[lay]['speedup'] = res[lay]['throughput'] / base
        LAYOUT = max(res, key=lambda l: res[l]['speedup']); SPEEDUP = res[LAYOUT]['speedup']
        json.dump(dict(layout=list(LAYOUT), speedup=SPEEDUP, timed={f'{n}x{t}': v for (n, t), v in res.items()},
                       bench=[(c['task'], c['act'], c['size']) for c in bench], worker_gb=rss / 1e9, ram_total_gb=(total or 0) / 1e9,
                       ram_free_gb=(avail or 0) / 1e9, cpus=CPU_LIST, machine=platform.node(), time=time.strftime('%Y-%m-%d %H:%M:%S')),
                  open(LAYOUT_PATH, 'w'), indent=1)
        print('speed-up against one run at a time:', {f'{n}x{t}': round(v['speedup'], 2) for (n, t), v in res.items()}, flush=True)
    else:
        if LAYOUT[0] > fit: print(f'memory has room for {fit} workers today, not {LAYOUT[0]}', flush=True); LAYOUT = (fit, LAYOUT[1])
        more, _ = started([Worker(k, cp, LAYOUT[1]) for k, cp in enumerate(chunks(*LAYOUT)[1:], 1)])
        POOL = [first] + more
    configure(POOL, LAYOUT)
    for w in POOL[LAYOUT[0]:]: w.stop()
    POOL = POOL[:LAYOUT[0]]
    print(f'{len(POOL)} workers x {LAYOUT[1]} torch threads on CPUs {CPU_LIST} (about {SPEEDUP:.1f}x the runs per hour of one at a time); '
          f'their logs: {WLOG}', flush=True)

USE_POOL = WORKERS != 1 and not IN_COLAB and all(DEV_FOR[t] == 'cpu' for t in TASKS)
if USE_POOL:
    kill_leftovers()
    try:
        setup_pool()
    except Exception:                                   # the grid must not stop for this: run one at a time, as before v7
        traceback.print_exc()
        for w in POOL:
            try: w.p.kill()
            except Exception: pass
        POOL, LAYOUT, SPEEDUP = [], None, 1.0
        print(f'the parallel workers could not be set up (above; worker logs in {WLOG}): running one run at a time', flush=True)
else:
    print('one run at a time' + (' (WORKERS = 1)' if WORKERS == 1 else ' (Colab, or a task on the GPU)'))

# 6. Run the grid (until this session's budget)
GRID = build_grid(best_lr)
for c in GRID: c['device'], c['machine'], c['threads'] = DEV_FOR[c['task']], platform.node(), torch.get_num_threads()
KEEP = {M.run_id(c) for c in GRID}
print('finished runs moved to superseded/ (not in this grid, or learning rate changed):', M.supersede(ROOT, KEEP))
M.write_manifest(ROOT, GRID)
import traceback
APPROVALS = os.path.join(ROOT, 'env', 'tier_approvals.json')
def tier_text(k):
    prev = [c for c in GRID if tier_of(c) == k - 1]; nxt = [c for c in GRID if tier_of(c) == k and not M.Run(ROOT, c, CODE_HASH).is_done()]
    done = sum(M.Run(ROOT, c, CODE_HASH).is_done() for c in prev); failed = sum(M.Run(ROOT, c, CODE_HASH).is_failed() for c in prev)
    return (f'Size tier {k - 1} (up to {TIER_CAPS[k - 2] // 1000}K) is finished: {done} of {len(prev)} runs done, {failed} failed. '
            f'Summaries are in results/.\n\nStart tier {k} (up to {TIER_CAPS[k - 1] // 1000}K) now? {len(nxt)} runs, about '
            f'{sum(map(est_seconds, nxt)) / 3600 / SPEEDUP:.0f} h on this machine.\n\nYes: start it. No: stop here (start the grid again to be asked again).')
def ask_next_tier(k):
    """stop and ask before size tier k: a message box on the desktop, APPROVE_TIER on Colab; a Yes is kept in env/"""
    ok = json.load(open(APPROVALS)) if os.path.exists(APPROVALS) else {}
    if str(k) in ok: return True
    M.write_manifest(ROOT, GRID); M.aggregate(ROOT, run_ids=KEEP); text = tier_text(k); print(text, flush=True)
    if SMOKE: print('smoke test: tier', k, 'approved without asking'); return True
    if os.name == 'nt' and not IN_COLAB:
        import ctypes; k32 = ctypes.windll.kernel32
        k32.SetThreadExecutionState(0x80000000)                              # the PC may sleep while the question waits
        yes = ctypes.windll.user32.MessageBoxW(None, text, 'AGRNU grid: start the next size tier?', 0x4 | 0x20 | 0x10000 | 0x40000) == 6
        k32.SetThreadExecutionState(0x80000000 | 0x00000001)
    else:
        yes = APPROVE_TIER >= k
    print('answer:', 'yes' if yes else 'no', flush=True)
    if yes: ok[str(k)] = time.strftime('%Y-%m-%d %H:%M:%S'); json.dump(ok, open(APPROVALS, 'w'), indent=1)
    return yes
pending = [c for c in GRID if not M.Run(ROOT, c, CODE_HASH).is_done() and (RETRY_FAILED or not M.Run(ROOT, c, CODE_HASH).is_failed())
           and c['task'] not in SKIP_TASKS and ONLY_DEVICE in (None, c['device'])]
print(f'{len(GRID)} runs, {len(pending)} to do here, about {sum(map(est_seconds, pending)) / 3600 / SPEEDUP:.1f} h | by size tier:',
      {k: f'{sum(tier_of(c) == k for c in pending)} runs, {sum(est_seconds(c) for c in pending if tier_of(c) == k) / 3600 / SPEEDUP:.1f} h' for k in range(1, len(TIER_CAPS) + 1)})
def run_line(i, c, ev, seconds, k=None):
    key = TASKS[c['task']].primary
    if ev.get('diverged_at_step') is not None: print('  diverged at step', ev['diverged_at_step'])
    print(f"[{i}/{len(pending)}] {c['block']:4s} {c['task']:12s} {c['act']:12s} {c['size']:>6} {c['loss']:5s} seed {c['seed']} "
          f"{seconds / 60:5.1f} min  {key} {ev[key]:.3f}" + (f'  (worker {k})' if k is not None else ''), flush=True)
cur_tier = None
if POOL:                                                # v7: runs side by side, same order, same STOP and tier rules
    free, running, starting, todo, stop_msg, restarts = list(POOL), {}, set(), list(enumerate(pending, 1)), None, 0
    try:
        while True:
            while free and todo and stop_msg is None:
                i, c = todo[0]
                if os.path.exists(STOP_FILE):
                    stop_msg = 'STOP file found: stopping (delete it, or start the grid again, to continue)'
                    if running: print(f'STOP file found: no new runs; waiting for the {len(running)} runs in progress', flush=True)
                    break
                k = tier_of(c)
                if k != cur_tier:
                    if running: break                                       # finish this tier's runs before asking
                    if k > 1 and not ask_next_tier(k): stop_msg = f'stopped before size tier {k}: start the grid again to be asked again'; break
                    print(f'---- size tier {k} (up to {TIER_CAPS[k - 1] // 1000}K)', flush=True); cur_tier = k
                if time_left() < est_seconds(c): stop_msg = 'session budget reached: run the notebook again to continue'; break
                todo.pop(0)
                if M.Run(ROOT, c, CODE_HASH).is_done(): continue              # finished meanwhile by a second notebook
                w = free.pop(0)
                if w.send(kind='run', cfg=c): running[w] = (i, c, time.time())
                else: todo.insert(0, (i, c))                                  # this worker has ended: its None arrives below
            if not running and not starting: break
            w, msg = INBOX.get()
            if msg is not None and msg.get('kind') == 'ready':
                starting.discard(w); free.append(w); print(f'worker {w.k} restarted', flush=True); continue
            if msg is not None and msg.get('kind') != 'run': continue
            job = running.pop(w, None); starting.discard(w)
            if msg is None:                                                   # the worker process ended
                if job: print(f'worker {w.k} ended unexpectedly during {M.rel(job[1])}: that run is redone at the next start', flush=True)
                else: print(f'worker {w.k} ended unexpectedly', flush=True)
                if w in POOL: POOL.remove(w)
                if w in free: free.remove(w)
                if restarts < 3 and stop_msg is None:
                    restarts += 1; nw = Worker(w.k, w.cpus, w.threads); POOL.append(nw); starting.add(nw)
                continue
            if job is None: continue
            i, c, t0 = job
            if msg['status'] == 'failed': print('FAILED', msg['rel']); print(msg['error'][-600:], flush=True)
            elif msg['status'] == 'trained': run_line(i, c, msg['ev'], msg['seconds'], w.k)
            free.append(w)
    finally:
        for w in POOL: w.stop()
    if stop_msg: print(stop_msg, flush=True)
    if todo and not stop_msg: print(f'no workers left: {len(todo)} runs not started (start the grid again)', flush=True)
else:
    for i, c in enumerate(pending, 1):
        if os.path.exists(STOP_FILE):
            print('STOP file found: stopping (delete it, or start the grid again, to continue)'); break
        k = tier_of(c)
        if k != cur_tier:
            if k > 1 and not ask_next_tier(k): print(f'stopped before size tier {k}: start the grid again to be asked again'); break
            print(f'---- size tier {k} (up to {TIER_CAPS[k - 1] // 1000}K)', flush=True); cur_tier = k
        if time_left() < est_seconds(c):
            print('session budget reached: run the notebook again to continue'); break
        if M.Run(ROOT, c, CODE_HASH).is_done(): continue                          # finished meanwhile by a second notebook
        t0 = time.time()
        try:
            st, ev = TR.run_one(ROOT, TASKS[c['task']], c, CODE_HASH, c['device'])
        except Exception:
            M.Run(ROOT, c, CODE_HASH).fail(traceback.format_exc()); print('FAILED', M.rel(c)); print(traceback.format_exc()[-600:]); continue
        key = TASKS[c['task']].primary
        if ev.get('diverged_at_step') is not None: print('  diverged at step', ev['diverged_at_step'])
        print(f"[{i}/{len(pending)}] {c['block']:4s} {c['task']:12s} {c['act']:12s} {c['size']:>6} {c['loss']:5s} seed {c['seed']} "
              f"{(time.time() - t0) / 60:5.1f} min  {key} {ev[key]:.3f}", flush=True)
M.write_manifest(ROOT, GRID)

# 7. Summaries
path = M.aggregate(ROOT, run_ids={M.run_id(c) for c in build_grid(best_lr)})
man = pd.read_csv(os.path.join(ROOT, 'manifest.csv'))
print(man.groupby(['status']).size().to_string())
if path:
    s = pd.read_csv(path); print(s.groupby(['block', 'task']).size().unstack(fill_value=0).to_string())
fail = man[man.status == 'failed']
if len(fail): print('failed runs (their FAILED file holds the traceback):'); print(fail[['path']].to_string(index=False))

print('==== end', time.strftime('%Y-%m-%d %H:%M:%S'), '====')
