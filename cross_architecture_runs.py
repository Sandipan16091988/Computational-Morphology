"""cross_architecture_runs.py: does the AGRNU shape census still record the task and the objective in other architectures?
(21 Dec 2026; follow-up to the 385-run morphology grid)

Design. Five datasets (text: charlm; speech: fsdd_digit; physics: lorenz; vision: mnist_rows; cross-modal: fourwave), each
on three architectures at 50K parameters, with AGRNU learned, under both losses (cause-side and traditional), 5 seeds:
  SeqNet       the grid's network (recurrence + linear attention): its 50K runs are already in the grid, except MNIST with
               the traditional loss, which is run here (5 runs, built like the grid's own runs)
  transformer  'tf': attention only, no recurrence                        2 losses x 5 datasets x 5 seeds = 50 runs
  1D CNN       'tcn': causal dilated convolution only, no recurrence      2 losses x 5 datasets x 5 seeds = 50 runs
The tasks, losses, evaluation, census, training code and settings are the grid's, unchanged (agrnu_code, checked against
the grid's last code version); only the network differs (agrnu_arch_code/agrnu_arch.py). Every architecture sees every
dataset, so task and architecture can be separated.

Learning rates. Tuned for each dataset and new architecture under BOTH losses (the GELU fourwave lesson): practice runs at
1e-3, 3e-3, 1e-2 (seed 99, 25 % of the steps), 60 runs. One learning rate per dataset and architecture serves both losses, so
the loss is never confounded with the learning rate: the one whose worse rank over the two losses is best (ties: the better
rank sum, then the cause-side loss's best). If it is at the edge of the values tried, the next value out (3e-4 or 3e-2) is
tried too, once. The 5 SeqNet MNIST runs use the grid's learning rate, as the grid's own traditional-loss runs did.

Order. The learning-rate check first, then seed 0 of all 105 runs; the script then STOPS so seed 0 can be checked. Start it
again to run seeds 1-4 (finished runs are always skipped; --no-pause runs straight through).
Time (estimated, 5 workers x 2 threads): the new networks have no loop over time steps and train 6-7 times faster per step
than SeqNet (timed in the cloud, 21 Dec 2026). About 40 min to the seed 0 check, then about 1-2 h for seeds 1-4. The 5
SeqNet MNIST runs take about 12 min each, as in the grid.

The analysis plan and its pass/fail rules are fixed before any run, in results/PREREGISTRATION.md (written at the first start).

Where things go (the grid's folders are only read, never written):
  E:\\AGRNUARCHIVE\\agrnu_cross_arch\\             runs/, private/, code/, env/, manifest.csv, practice/ (learning-rate check)
  ...\\results\\                                   PREREGISTRATION.md, cross_arch_runs.csv, cross_arch_census_by_checkpoint.csv,
                                                  cross_arch_summary.md
  E:\\AGRNUARCHIVE\\cross_architecture_log.txt     progress; worker logs in worker_logs_cross_arch\\
Data: read from the grid's folder (agrnu_morph\\data), checked by the same sha256 sums.

Start: start_cross_architecture.bat (or python -u cross_architecture_runs.py). Stop after the runs in progress:
stop_cross_architecture.bat. Safe to start again at any time.
Options: --no-pause   --summary-only   --workers 5 --threads 2   --smoke (tiny runs, fake data, separate _smoke folder)
"""
import argparse, csv, glob, hashlib, itertools, json, math, os, platform, queue, statistics, subprocess, sys, threading, time

HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE)
ap = argparse.ArgumentParser()
ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2, 3, 4])
ap.add_argument('--workers', type=int, default=None, help='default: the grid\'s timed layout (5)')
ap.add_argument('--threads', type=int, default=None, help='default: the grid\'s timed layout (2)')
ap.add_argument('--cpu-set', type=int, default=10, help='use the last N logical CPUs, as the grid did (the first ones stay free)')
ap.add_argument('--no-pause', action='store_true', help='do not stop after seed 0')
ap.add_argument('--summary-only', action='store_true')
ap.add_argument('--smoke', action='store_true', help='tiny runs on fake data in a separate _smoke folder, to test the script')
ap.add_argument('--grid-root', default=None, help='the grid\'s folder (default: agrnu_morph next to this script)')
ap.add_argument('--allow-other-code', action='store_true', help='run even if agrnu_code differs from the grid\'s last version')
A = ap.parse_args()

TAG = '_smoke' if A.smoke else ''
LOG = os.path.join(HERE, f'cross_architecture{TAG}_log.txt')
class _Tee:
    def __init__(self, *s): self.s = [x for x in s if x is not None]          # pythonw has no console: sys.__stdout__ is None
    def write(self, t):
        for x in self.s: x.write(t); x.flush()
    def flush(self):
        for x in self.s: x.flush()
_logf = open(LOG, 'a', encoding='utf-8', buffering=1)
sys.stdout = _Tee(sys.__stdout__, _logf); sys.stderr = _Tee(sys.__stderr__, _logf)
print('\n==== start', time.strftime('%Y-%m-%d %H:%M:%S'), 'smoke test' if A.smoke else 'cross-architecture runs', '====', flush=True)

GRID_ROOT = A.grid_root or os.path.join(HERE, 'agrnu_morph')
ROOT = os.path.join(HERE, 'agrnu_cross_arch' + TAG)
PRACTICE = os.path.join(ROOT, 'practice')
RESULTS = os.path.join(ROOT, 'results')
CODE = os.path.join(HERE, 'agrnu_code')
ARCH_CODE = os.path.join(HERE, 'agrnu_arch_code')
STOP_FILE = os.path.join(HERE, 'STOP_CROSS_ARCH')
WLOG = os.path.join(HERE, 'worker_logs_cross_arch' + TAG)
DATA = os.path.join(ROOT, 'data') if A.smoke else os.path.join(GRID_ROOT, 'data')
GRID_CODE_HASH = '953ad905442e'                       # the code version of the grid's last 230 runs (v7.1)

DATASETS = ('charlm', 'fsdd_digit', 'lorenz', 'mnist_rows', 'fourwave')
ARCHS = ('tf', 'tcn')
LOSSES = ('cause', 'trad')
SIZE, ACT = 50_000, 'agrnu'
LR_GRID, LR_EDGES, PRACTICE_SEED, PRACTICE_FRAC = (1e-3, 3e-3, 1e-2), (3e-4, 3e-2), 99, 0.25
EXPECT = dict(steps=dict(fourwave=1500, charlm=3000, fsdd_digit=1500, lorenz=1500, mnist_rows=2344), batch=64, lr_shape=1.5e-3,
              lr_shape_end=3e-5, lr_net_end_frac=0.01, train_noise=0.05)        # the grid's settings, checked against its configs
PRIMARY = dict(charlm='neg_val_bpc_clean', fsdd_digit='test_acc_clean', lorenz='next_r2_clean', mnist_rows='test_acc_clean',
               fourwave='future_n05')                                           # the grid's main scores (higher = better)
SHOWN = dict(charlm=('val_bpc_clean', 'bits per character (lower = better)'), fsdd_digit=('test_acc_clean', 'test accuracy'),
             lorenz=('next_r2_clean', 'next-state R2'), mnist_rows=('test_acc_clean', 'test accuracy'), fourwave=('future_n05', 'future R2, noise 0.05'))
RETRO = dict(charlm='retro_acc_clean', fsdd_digit='retro_r2_clean', lorenz='retro_r2_clean', mnist_rows='retro_r2_clean',
             fourwave='readout_min_t50_59_n05')                                 # what the cause-side term trains
SH = ('unchanged', 'V-rectifier', 'rising', 'falling', 'bump', 'wiggle')       # the grid's census labels (flat is not used)

if os.name == 'nt' and not A.summary_only:
    import ctypes, msvcrt
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)  # keep the PC awake while this runs
    _lock = open(os.path.join(HERE, f'cross_arch{TAG}.lock'), 'w')
    try: msvcrt.locking(_lock.fileno(), msvcrt.LK_NBLCK, 1)
    except OSError: print('another copy of this script is running: exiting'); sys.exit(0)
    if not A.smoke:
        for other, what in (('grid.lock', 'the grid (run_grid.py)'), ('followup.lock', 'the GELU fourwave follow-up')):
            if not os.path.exists(os.path.join(HERE, other)): continue
            _g = open(os.path.join(HERE, other), 'a')
            try: msvcrt.locking(_g.fileno(), msvcrt.LK_NBLCK, 1); msvcrt.locking(_g.fileno(), msvcrt.LK_UNLCK, 1)
            except OSError: print(f'{what} is running: start this when it has finished'); sys.exit(0)
            finally: _g.close()
if os.path.exists(STOP_FILE) and not A.summary_only: os.remove(STOP_FILE)

sys.path[:0] = [ARCH_CODE, CODE]
import morph_runs as M                                # the grid's own bookkeeping: same run ids, folders and DONE files

def files_hash(files):
    """morph_runs.snapshot_code's hash, without copying anything"""
    h = hashlib.sha1()
    for f in sorted(files): h.update(os.path.basename(f).encode()); h.update(open(f, 'rb').read().replace(b'\r\n', b'\n'))
    return h.hexdigest()[:12]

def pyfiles(d): return sorted(os.path.join(d, f) for f in os.listdir(d) if f.endswith('.py'))

# ---------------------------------------------------------------- the analysis plan, fixed before any run
PREREG = """# Cross-architecture runs: analysis plan, fixed before any run

Written {when} by cross_architecture_runs.py, before the first run. The analysis follows it; anything else is reported as
exploratory.

## Question
Does the AGRNU shape census record the training conditions (task, objective) in architectures other than SeqNet, and is
the record a property of the training conditions rather than of one network?

## Runs
- 5 datasets: charlm (text), fsdd_digit (speech), lorenz (physics), mnist_rows (vision), fourwave (cross-modal).
- 3 architectures at 50K parameters, AGRNU learned: SeqNet (recurrence + linear attention; the grid's runs, plus 5 MNIST
  traditional-loss runs made here), transformer (attention only), causal dilated 1D CNN (convolution only).
- 2 losses (cause-side, traditional) x 5 seeds: 150 runs in all, 105 of them new.
- Learning rates tuned under both losses, one per dataset and new architecture (see the script's header).

## Census feature
For each run and checkpoint: the share of each calibrated label ({labels}) among the architecture's compared units:
SeqNet's post-layer units (L1 + L2), the transformer's MLP units (L1 + L2), the CNN's units after each convolution (L1-L6).
SeqNet's attention units have no counterpart and are left out. Final checkpoint unless stated.
Classifiers, as in the grid: logistic regression on standardised shares (primary) and the nearest run by L1 distance (1-NN,
reported beside it). Balanced accuracy; p-value from 200 label shuffles (floor 0.005).

## Tests and their verdicts
1. Reproducibility, per architecture. In each (dataset, loss) cell: median total-variation distance between the 5 seeds'
   shares, divided by the distance that sampling noise alone gives for that cell's unit count (multinomial draws, as in
   the grid). PASS: median ratio over the architecture's 10 cells <= 1.5 and no cell above 2.5 (the grid at 50K: median
   1.15 at the final checkpoint, largest 2.15). PARTLY: median <= 1.5 but some cell above 2.5. FAIL: median above 1.5.
2. Task or architecture? 15 cells (5 datasets x 3 architectures) per loss, each the mean over seeds. S = median distance
   between cells of the same dataset in different architectures minus median distance between cells of the same
   architecture with different datasets. p-value: 2000 shuffles of the dataset labels within each architecture.
   TASK DOMINATES: S < 0 with p < 0.05 under both losses. ARCHITECTURE DOMINATES: S > 0 under both losses. Otherwise MIXED.
3. Fossil-record test (the key test). Name the dataset (5 classes, chance 0.20) of runs from one architecture, with
   classifiers trained only on the other two architectures (both losses, all seeds), for each of the 3 architectures.
   SURVIVES: logistic p < 0.05 for all 3 held-out architectures. PARTLY: 1 or 2 of 3. DOES NOT SURVIVE: none.
   Secondary (reported, not a verdict): the same with each architecture's shares centred on that architecture's own mean
   (no labels used), which asks whether the record is a shift relative to each architecture's baseline.
4. The objective's mark. (a) Within each architecture: name the loss of each run with a classifier per dataset, holding out
   one seed at a time (the grid's 'loss, task given': 0.90 logistic). PASS per architecture: p < 0.05. (b) Across
   architectures: per dataset, train on two architectures and name the loss in the third. PASS: p < 0.05 for at least 2
   of the 3 held-out architectures.
5. When the record is laid down (secondary): tests 3 and 4a at 10, 25, 50 and 75 % of training.

## Reported alongside
Main score and retrodiction score per cell (mean, SD, Welch t-test cause vs traditional per dataset and architecture);
share of unchanged units; runs that diverged or failed. A run that diverged stays in the census tests and is flagged.

## Known limits
- SeqNet's learning rates were tuned under the cause-side loss only; the new architectures' under both losses.
- One architecture of each kind, one size (50K): differences between architectures mix kind and that design's details.
"""
def write_prereg():
    os.makedirs(RESULTS, exist_ok=True); p = os.path.join(RESULTS, 'PREREGISTRATION.md')
    if not os.path.exists(p):
        open(p, 'w', encoding='utf-8').write(PREREG.format(when=time.strftime('%Y-%m-%d %H:%M'), labels=', '.join(SH)))
        print('analysis plan fixed:', p, flush=True)
    return p


# ---------------------------------------------------------------- summary (no sklearn needed: test 1 and the tables only)
def _shares(rows, groups):
    g = [r for r in rows if r['group'] in groups]; n = len(g)
    return n, {s: (sum(r['shape'] == s for r in g) / n if n else float('nan')) for s in SH}

def _retro(ds, ev):
    """the retrodiction score. fourwave: the worst past-wave read-out over the states the cause-side term trains (the last
    retro_K = 10, t = 50-59, noise 0.05). Not over t = 40-59 (eval.json's readout_min_n05): no read-out is trained on states
    40-49, and a network without recurrence scores 0 there (amended 21 Dec 2026, after seed 0)"""
    if ds == 'fourwave':
        ro = (ev.get('curves_t40_59') or {}).get('n05', {}).get('type_readout')
        return min(ro[10:]) if ro else None
    return ev.get(RETRO[ds])

def _read_run(d, source):
    cfg = json.load(open(os.path.join(d, 'config.json'))); ev = json.load(open(os.path.join(d, 'eval.json')))
    import agrnu_arch as AA
    arch = cfg.get('arch', 'seqnet'); ds = cfg.get('dataset', cfg['task'])
    cen = list(csv.DictReader(open(os.path.join(d, 'census.csv'))))
    steps = sorted({int(r['step']) for r in cen}); out = []
    for st in steps:
        n, sh = _shares([r for r in cen if int(r['step']) == st], AA.MAIN_GROUPS[arch])
        out.append(dict(source=source, run_id=cfg['run_id'], dataset=ds, arch=arch, loss=cfg['loss'], seed=cfg['seed'], step=st,
                        ckpt=round(100 * st / cfg['steps']), n_units=n, **sh))
    base = dict(source=source, run_id=cfg['run_id'], dataset=ds, arch=arch, loss=cfg['loss'], seed=cfg['seed'], lr_net=cfg['lr_net'],
                width=cfg.get('width'), n_params=ev.get('n_params'), primary=ev.get(PRIMARY[ds]), shown=ev.get(SHOWN[ds][0]),
                retro=_retro(ds, ev), diverged_at_step=ev.get('diverged_at_step'), train_seconds=ev.get('train_seconds'))
    fin = out[-1] if out else {}
    base.update(n_units=fin.get('n_units'), **{s: fin.get(s) for s in SH})
    return base, out

def summarise(cfgs=None):
    runs, ck = [], []
    gman = os.path.join(GRID_ROOT, 'manifest.csv')
    if os.path.exists(gman):                          # the SeqNet reference: the grid's 50K learned-AGRNU runs of these datasets
        for r in csv.DictReader(open(gman)):
            if r['task'] in DATASETS and r['act'] == ACT and int(float(r['size'])) == SIZE and r['status'] == 'done':
                d = os.path.join(GRID_ROOT, 'runs', r['path'].replace('\\', os.sep))
                if os.path.exists(os.path.join(d, 'DONE')): a, b = _read_run(d, 'grid'); runs.append(a); ck += b
    for done in glob.glob(os.path.join(ROOT, 'runs', '**', 'DONE'), recursive=True):
        a, b = _read_run(os.path.dirname(done), 'cross_arch'); runs.append(a); ck += b
    if not runs: print('nothing to summarise yet', flush=True); return
    os.makedirs(RESULTS, exist_ok=True)
    keys = ['source', 'run_id', 'dataset', 'arch', 'loss', 'seed', 'lr_net', 'width', 'n_params', 'primary', 'shown', 'retro',
            'diverged_at_step', 'train_seconds', 'n_units'] + list(SH)
    order = lambda r: (DATASETS.index(r['dataset']), (('seqnet',) + ARCHS).index(r['arch']), r['loss'], r['seed'])
    with open(os.path.join(RESULTS, 'cross_arch_runs.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(sorted(runs, key=order))
    with open(os.path.join(RESULTS, 'cross_arch_census_by_checkpoint.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['source', 'run_id', 'dataset', 'arch', 'loss', 'seed', 'step', 'ckpt', 'n_units'] + list(SH))
        w.writeheader(); w.writerows(sorted(ck, key=lambda r: (order(r), r['step'])))
    cells = {}
    for r in runs: cells.setdefault((r['dataset'], r['arch'], r['loss']), []).append(r)
    import numpy as np
    rng = np.random.default_rng(0)
    def noise_tv(p, n, draws=500):                    # the grid's sampling-noise distance (grid_checkpoint_analysis.noise_tv)
        p = np.asarray(p, float); p = p / p.sum()
        a, b = rng.multinomial(n, p, size=draws) / n, rng.multinomial(n, p, size=draws) / n; return float(np.median(0.5 * np.abs(a - b).sum(1)))
    lines = ['| dataset | architecture | loss | seeds | main score: mean (SD) | retrodiction | unchanged units | seed distance / noise |',
             '|---|---|---|---|---|---|---|---|']
    ratios = {}
    for ds in DATASETS:
        for arch in ('seqnet',) + ARCHS:
            for lo in LOSSES:
                g = cells.get((ds, arch, lo), [])
                if not g: lines.append(f'| {ds} | {arch} | {lo} | 0 | | | | |'); continue
                v = [r['shown'] for r in g if r['shown'] is not None and math.isfinite(r['shown'])]
                rv = [r['retro'] for r in g if r['retro'] is not None and math.isfinite(r['retro'])]
                X = [[r[s] for s in SH] for r in g if r['n_units']]; ratio = ''
                if len(X) >= 2:
                    d = [0.5 * sum(abs(a - b) for a, b in zip(X[i], X[j])) for i, j in itertools.combinations(range(len(X)), 2)]
                    n = int(statistics.median(r['n_units'] for r in g if r['n_units']))
                    p = [sum(col) / len(X) for col in zip(*X)]                     # the 6 labels, renormalised, as in the grid
                    rt = statistics.median(d) / max(noise_tv(p, n), 1e-9); ratios[(ds, arch, lo)] = rt; ratio = f'{rt:.2f}'
                sd = f' ({statistics.stdev(v):.3f})' if len(v) > 1 else ''
                div = sum(r['diverged_at_step'] is not None for r in g)
                lines.append(f"| {ds} | {arch} | {lo} | {len(g)}{f' ({div} diverged)' if div else ''} | {statistics.mean(v):.3f}{sd} | "
                             f"{statistics.mean(rv):.3f} | {statistics.mean(r['unchanged'] for r in g if r['n_units']):.2f} | {ratio} |" if v else
                             f'| {ds} | {arch} | {lo} | {len(g)} | (no score) | | | {ratio} |')
    t1 = []
    for arch in ('seqnet',) + ARCHS:
        rs = [v for (ds, a, lo), v in ratios.items() if a == arch]
        if len(rs) < len(DATASETS) * len(LOSSES): t1.append(f'- {arch}: not yet ({len(rs)} of {len(DATASETS) * len(LOSSES)} cells have 2 or more seeds)'); continue
        med, top = statistics.median(rs), max(rs)
        verdict = 'PASS' if med <= 1.5 and top <= 2.5 else 'PARTLY' if med <= 1.5 else 'FAIL'
        t1.append(f'- {arch}: {verdict} (median ratio {med:.2f}, largest {top:.2f})')
    names = {k: v[1] for k, v in SHOWN.items()}
    status = ''
    if cfgs:
        dn = sum(M.Run(ROOT, c, CODE_HASH).is_done() for c in cfgs); fl = sum(M.Run(ROOT, c, CODE_HASH).is_failed() for c in cfgs)
        status = f'{dn} of {len(cfgs)} new runs finished' + (f', {fl} failed' if fl else '') + '.\n\n'
    md = os.path.join(RESULTS, 'cross_arch_summary.md')
    open(md, 'w', encoding='utf-8').write(
        '# Cross-architecture runs: summary\n\n' + status +
        'Main score per dataset: ' + '; '.join(f'{k}: {v}' for k, v in names.items()) + '. Retrodiction: what the cause-side term '
        'trains (' + '; '.join(f'{k}: {v}' for k, v in RETRO.items()) + '). Unchanged units: share of the compared units '
        '(SeqNet post-layer, transformer MLP, CNN convolution units) at the final checkpoint. Seed distance / noise: test 1 of '
        'PREREGISTRATION.md (median distance between seeds over the distance sampling noise gives; the grid at 50K: 1.15).\n\n'
        + '\n'.join(lines) + '\n\n## Test 1, reproducibility (PREREGISTRATION.md)\n' + '\n'.join(t1) +
        '\n\nTests 2-5 need all runs; they are run by the analysis afterwards, from cross_arch_runs.csv and '
        'cross_arch_census_by_checkpoint.csv.\n')
    print('\n'.join(lines)); print('\n'.join(t1)); print('written:', md, flush=True)


# ---------------------------------------------------------------- code, configs
if not os.path.isdir(ARCH_CODE) or not os.path.isdir(CODE): raise SystemExit(f'need {CODE} and {ARCH_CODE} next to this script')
GRID_FILES, ARCH_FILES = pyfiles(CODE), pyfiles(ARCH_CODE)
CODE_HASH = files_hash(GRID_FILES + ARCH_FILES)
if A.summary_only:
    summarise(); sys.exit(0)
if files_hash(GRID_FILES) != GRID_CODE_HASH and not (A.smoke or A.allow_other_code):
    raise SystemExit(f'agrnu_code is version {files_hash(GRID_FILES)}, not the grid\'s {GRID_CODE_HASH}: the runs would not be '
                     'comparable. Check agrnu_code (or pass --allow-other-code).')
import tasks as TK, agrnu_arch as AA
M.init_root(ROOT); M.init_root(PRACTICE)
assert M.snapshot_code(ROOT, GRID_FILES + ARCH_FILES) == CODE_HASH; M.snapshot_code(PRACTICE, GRID_FILES + ARCH_FILES)
M.session_env(ROOT)
write_prereg()

DROP = ('run_id', 'code_hash', 'threads', 'worker_cpus', 'device', 'machine')
def grid_cfg(task, loss, seed):
    found = sorted(glob.glob(os.path.join(GRID_ROOT, 'runs', task, ACT, str(SIZE), loss, f'seed{seed}_*', 'config.json')))
    if not found: raise SystemExit(f'no grid config for {task} {ACT} {SIZE} {loss} seed {seed} in {GRID_ROOT}')
    return {k: v for k, v in json.load(open(found[0])).items() if k not in DROP}

TEMPLATE = {}
for ds in DATASETS:                                   # settings copied from the grid's own runs, then checked
    g = grid_cfg(ds, 'cause', 0)
    keep = ('steps', 'batch', 'lr_net_end_frac', 'lr_shape', 'lr_shape_end', 'train_noise', 'retro_K') + (('fw_fit',) if 'fw_fit' in g else ())
    TEMPLATE[ds] = {k: g[k] for k in keep}
    bad = [k for k, v in EXPECT.items() if (v[ds] if isinstance(v, dict) else v) != TEMPLATE[ds][k]]
    if bad and not A.smoke: raise SystemExit(f'the grid\'s {ds} config differs from the expected settings in {bad}: check before running')
    if A.smoke: TEMPLATE[ds]['steps'] = 8

WIDTH = {}
for ds in DATASETS:                                   # widths at 50K (the model's shape needs only charlm's real vocabulary)
    for arch in ARCHS:
        t = AA.ArchTask(ds, arch); t.load(DATA, fake=A.smoke or ds != 'charlm')
        WIDTH[(ds, arch)] = TK.solve_width(t, ACT, SIZE)

def cfg_for(ds, arch, loss, seed, lr, block, steps=None):
    w, n = WIDTH[(ds, arch)]
    c = dict(block=block, task=f'{ds}__{arch}', dataset=ds, arch=arch, act=ACT, size=SIZE, loss=loss, seed=seed, width=w,
             n_params_planned=n, d_model=AA.tf_dims(w)[0] if arch == 'tf' else w, **TEMPLATE[ds], machine=platform.node(), device='cpu')
    c['lr_net'] = lr
    if steps: c['steps'] = steps
    return c

def seqnet_mnist_trad(seed):
    """the grid's missing reference cell: SeqNet, MNIST rows, traditional loss, built from the grid's cause-side config"""
    c = grid_cfg('mnist_rows', 'cause', seed); c.update(loss='trad', block='loss', dataset='mnist_rows', arch='seqnet',
                                                       machine=platform.node(), device='cpu')
    if A.smoke: c['steps'] = 8
    return c

def task_specs(cfgs):
    return {c['task']: ['ArchTask', [c['dataset'], c['arch']]] for c in cfgs}

print(f'code {CODE_HASH} (grid code {files_hash(GRID_FILES)} + agrnu_arch_code) | folder {ROOT}', flush=True)
print('widths at 50K (AGRNU units per layer, parameters):', {f'{ds}|{a}': WIDTH[(ds, a)] for ds in DATASETS for a in ARCHS}, flush=True)


# ---------------------------------------------------------------- workers (the grid's grid_worker.py and protocol)
n_cpu = os.cpu_count() or 1
CPU_LIST = list(range(n_cpu - A.cpu_set, n_cpu)) if (A.cpu_set and n_cpu > A.cpu_set) else list(range(n_cpu))
layout_path = os.path.join(GRID_ROOT, 'env', f'layout_{platform.node()}_{len(CPU_LIST)}cpu.json')
lay = json.load(open(layout_path))['layout'] if os.path.exists(layout_path) else [5, 2]
NW0, NT = A.workers or int(lay[0]), A.threads or int(lay[1])
if A.smoke: NW0, NT = min(NW0, 2), 1
def _pyexe():
    exe = sys.executable
    if os.name == 'nt' and os.path.basename(exe).lower() == 'pythonw.exe':
        alt = os.path.join(os.path.dirname(exe), 'python.exe')
        if os.path.exists(alt): return alt
    return exe

class Worker:
    """one worker process; its messages go to its pool's own inbox (a later pool never reads an earlier pool's messages)"""
    def __init__(self, k, cpus, threads, root, specs, inbox):
        self.k, self.cpus, self.threads, self.root, self.specs, self.inbox = k, list(cpus), int(threads), root, specs, inbox
        os.makedirs(WLOG, exist_ok=True); log = os.path.join(WLOG, f'worker{k}.txt'); self.err = open(log, 'a', encoding='utf-8')
        args = [_pyexe(), '-u', os.path.join(ARCH_CODE, 'arch_worker.py'), '--k', str(k), '--root', root, '--data', DATA,
                '--code-hash', CODE_HASH, '--tasks', json.dumps(specs), '--cpus', ','.join(map(str, self.cpus)),
                '--threads', str(self.threads), '--log', log, '--parent', str(os.getpid()), '--low-priority'] + ['--smoke'] * A.smoke
        env = {**os.environ, 'PYTHONPATH': os.pathsep.join([ARCH_CODE, CODE] + [p for p in os.environ.get('PYTHONPATH', '').split(os.pathsep) if p])}
        self.p = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.err, text=True, encoding='utf-8',
                                  bufsize=1, env=env, creationflags=0x08000000 if os.name == 'nt' else 0)
        threading.Thread(target=self._read, daemon=True).start()
    def _read(self):
        for line in self.p.stdout:
            if line.startswith('@@'): self.inbox.put((self, json.loads(line[2:])))
        self.inbox.put((self, None))
    def send(self, **job):
        try: self.p.stdin.write(json.dumps(job) + '\n'); self.p.stdin.flush(); return True
        except (OSError, ValueError): return False
    def stop(self):
        self.send(kind='quit')
        try: self.p.wait(60)
        except subprocess.TimeoutExpired: self.p.kill()

def wait_ready(ws, inbox, timeout=900):
    got, end = set(), time.time() + timeout
    while len(got) < len(ws):
        try: w, msg = inbox.get(timeout=max(0.1, end - time.time()))
        except queue.Empty: break
        if msg is None: print(f'worker {w.k} ended while starting (log: {WLOG})', flush=True); got.add(w)
        elif msg.get('kind') == 'ready': got.add(w); w.ready = True
    for w in ws:
        if not getattr(w, 'ready', False): w.p.kill()
    return [w for w in ws if getattr(w, 'ready', False)]

def run_pool(root, cfgs, label):
    """train every unfinished config in cfgs (in order) on the worker pool; returns 'stopped' if the stop file ended it"""
    todo = [c for c in cfgs if not M.Run(root, c, CODE_HASH).is_done()]
    if not todo: return None
    nw = max(1, min(NW0, len(CPU_LIST) // NT, len(todo))); chunks = [CPU_LIST[j * NT:(j + 1) * NT] for j in range(nw)]
    specs, inbox = task_specs(todo), queue.Queue()
    pool = wait_ready([Worker(k, cp, NT, root, specs, inbox) for k, cp in enumerate(chunks)], inbox)
    if not pool: raise SystemExit(f'no worker started: see {WLOG}')
    print(f'{label}: {len(todo)} runs on {len(pool)} workers x {NT} threads (CPUs {CPU_LIST}); worker logs in {WLOG}', flush=True)
    free, running, starting, queue_, stop, restarts, n, t_start = list(pool), {}, set(), list(todo), None, 0, len(todo), time.time()
    secs = {}
    try:
        while True:
            while free and queue_ and stop is None:
                if os.path.exists(STOP_FILE):
                    stop = 'STOP_CROSS_ARCH found: no new runs (start the script again to continue)'
                    if running: print(f'{stop}; waiting for the {len(running)} runs in progress', flush=True)
                    break
                c = queue_.pop(0)
                if M.Run(root, c, CODE_HASH).is_done(): continue
                w = free.pop(0)
                if w.send(kind='run', cfg=c): running[w] = (c, time.time())
                else: queue_.insert(0, c)
            if not running and not starting: break
            w, msg = inbox.get()
            if msg is not None and msg.get('kind') == 'ready':
                starting.discard(w); free.append(w); print(f'worker {w.k} restarted', flush=True); continue
            if msg is not None and msg.get('kind') != 'run': continue
            job = running.pop(w, None); starting.discard(w)
            if msg is None:
                print(f'worker {w.k} ended unexpectedly' + (f' during {M.rel(job[0])}: that run is redone at the next start' if job else ''), flush=True)
                if w in free: free.remove(w)
                if restarts < 3 and stop is None:
                    restarts += 1; nw_ = Worker(w.k, w.cpus, w.threads, root, specs, inbox); starting.add(nw_); pool.append(nw_)
                continue
            if job is None: continue
            c, t0 = job
            if msg['status'] == 'failed': print('FAILED', msg['rel']); print(msg['error'][-600:], flush=True)
            else:
                ev = msg.get('ev') or {}; secs.setdefault(c['task'], []).append(msg['seconds'])
                left = sum(statistics.mean(secs.get(q['task'], [statistics.mean(sum(secs.values(), []))])) for q in queue_) / max(1, len(pool))
                print(f"[{n - len(queue_) - len(running)}/{n}] {c['task']:22s} {c['loss']:5s} lr {c['lr_net']:g} seed {c['seed']}  "
                      f"{msg['seconds'] / 60:5.1f} min  {PRIMARY[c['dataset']]} {ev.get(PRIMARY[c['dataset']], float('nan')):.3f}  "
                      f"(worker {w.k}; about {left / 3600:.1f} h of this phase left)", flush=True)
            free.append(w)
    finally:
        for w in pool: w.stop()
    if stop: print(stop, flush=True); return 'stopped'
    return None


# ---------------------------------------------------------------- 1. learning-rate check (both losses)
BEST = os.path.join(PRACTICE, 'best_lr.json')
def practice_cfgs(lrs_for):
    steps = lambda ds: max(2, int(TEMPLATE[ds]['steps'] * PRACTICE_FRAC))
    return [cfg_for(ds, arch, lo, PRACTICE_SEED, lr, 'practice', steps(ds)) for ds in DATASETS for arch in ARCHS
            for lr in lrs_for(ds, arch) for lo in LOSSES]

def practice_scores(cfgs):
    out = {}
    for c in cfgs:
        d = os.path.join(PRACTICE, 'runs', M.rel(c))
        if not os.path.exists(os.path.join(d, 'DONE')): continue
        v = json.load(open(os.path.join(d, 'eval.json'))).get(PRIMARY[c['dataset']])
        out[(c['dataset'], c['arch'], c['loss'], c['lr_net'])] = v if (v is not None and math.isfinite(v)) else -math.inf
    return out

def pick(scores, ds, arch, lrs):
    """one learning rate for both losses: best worst-rank, then best rank sum, then the cause-side loss's own best"""
    rank = {}
    for lo in LOSSES:
        order_ = sorted(lrs, key=lambda lr: -scores.get((ds, arch, lo, lr), -math.inf))
        for i, lr in enumerate(order_): rank[(lo, lr)] = i + 1
    return min(lrs, key=lambda lr: (max(rank[(lo, lr)] for lo in LOSSES), sum(rank[(lo, lr)] for lo in LOSSES), rank[('cause', lr)]))

def lr_check():
    if os.path.exists(BEST): return json.load(open(BEST))
    first = practice_cfgs(lambda ds, arch: LR_GRID)
    if run_pool(PRACTICE, first, 'learning-rate check (3 values x 2 losses)') == 'stopped': return None
    sc = practice_scores(first); tried = {(ds, a): list(LR_GRID) for ds in DATASETS for a in ARCHS}
    ext = []
    for (ds, a), lrs in tried.items():
        p = pick(sc, ds, a, lrs)
        if p == min(lrs): ext.append((ds, a, LR_EDGES[0]))
        elif p == max(lrs): ext.append((ds, a, LR_EDGES[1]))
    if ext:
        print('at the edge of the values tried, also trying:', [f'{ds}|{a}: {lr:g}' for ds, a, lr in ext], flush=True)
        more = [cfg_for(ds, a, lo, PRACTICE_SEED, lr, 'practice', max(2, int(TEMPLATE[ds]['steps'] * PRACTICE_FRAC)))
                for ds, a, lr in ext for lo in LOSSES]
        if run_pool(PRACTICE, more, 'learning-rate check, edge values') == 'stopped': return None
        sc.update(practice_scores(more))
        for ds, a, lr in ext: tried[(ds, a)].append(lr)
    best, rows, lines = {}, [], ['| dataset | architecture | loss | ' + ' | '.join(f'{lr:g}' for lr in sorted(set(LR_GRID + LR_EDGES))) +
                                 ' | its own best | chosen (both losses) |', '|---|---|---|' + '---|' * (len(LR_GRID) + 2) + '---|---|']
    for (ds, a), lrs in tried.items():
        p = pick(sc, ds, a, lrs); best[f'{ds}|{a}'] = p
        for lo in LOSSES:
            own = max(lrs, key=lambda lr: sc.get((ds, a, lo, lr), -math.inf))
            for lr in lrs: rows.append(dict(dataset=ds, arch=a, loss=lo, lr=lr, metric=sc.get((ds, a, lo, lr), 'failed'), chosen=(lr == p)))
            cells_ = [f"{sc[(ds, a, lo, lr)]:.3f}" if (ds, a, lo, lr) in sc else '' for lr in sorted(set(LR_GRID + LR_EDGES))]
            lines.append(f'| {ds} | {a} | {lo} | ' + ' | '.join(cells_) + f' | {own:g} | {p:g}{" (at the edge)" if p in (min(lrs), max(lrs)) else ""} |')
    with open(os.path.join(PRACTICE, 'lr_check.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['dataset', 'arch', 'loss', 'lr', 'metric', 'chosen']); w.writeheader(); w.writerows(rows)
    open(os.path.join(PRACTICE, 'lr_check.md'), 'w', encoding='utf-8').write(
        '# Learning-rate check, cross-architecture runs\n\nMain score (higher = better; charlm: minus bits per character) at 25 % of '
        f'the steps, seed {PRACTICE_SEED}. One learning rate per dataset and architecture serves both losses.\n\n' + '\n'.join(lines) + '\n')
    json.dump(best, open(BEST, 'w'), indent=1); print('\n'.join(lines), flush=True)
    return best


best_lr = lr_check()
if best_lr is None:
    print('stopped during the learning-rate check: start the script again to continue', flush=True); sys.exit(0)

# ---------------------------------------------------------------- 2. the runs, seed by seed
LONG_FIRST = ('charlm', 'fsdd_digit', 'lorenz', 'fourwave', 'mnist_rows')
MAIN = []
for s in A.seeds:
    for ds in LONG_FIRST:
        for a in ARCHS:
            for lo in LOSSES: MAIN.append(cfg_for(ds, a, lo, s, best_lr[f'{ds}|{a}'], 'xarch'))
    MAIN.append(seqnet_mnist_trad(s))
assert len({M.run_id(c) for c in MAIN}) == len(MAIN)
M.write_manifest(ROOT, MAIN)
seed0 = [c for c in MAIN if c['seed'] == min(A.seeds)]
pause = not A.no_pause and len(A.seeds) > 1 and any(not M.Run(ROOT, c, CODE_HASH).is_done() for c in seed0)
todo = seed0 if pause else MAIN
print(f'{len(MAIN)} runs ({sum(M.Run(ROOT, c, CODE_HASH).is_done() for c in MAIN)} finished); this session: '
      + (f'seed {min(A.seeds)} only, then stop for a check' if pause else 'all'), flush=True)
st = run_pool(ROOT, todo, f'seed {min(A.seeds)}' if pause else 'runs')
M.write_manifest(ROOT, MAIN)
summarise(MAIN)
if st is None and pause:
    print(f'\nSeed {min(A.seeds)} is done. Check it (cross_arch_summary.md), then start the script again for the other seeds.', flush=True)
print('==== end', time.strftime('%Y-%m-%d %H:%M:%S'), '====', flush=True)
