"""confound_checks.py: reviewer checks on the cross-architecture results that need no new training (21 Dec 2026).

Reads the 105 cross-architecture runs, the grid's 45 SeqNet 50K runs and, for C7 only, the 76 learning-rate practice runs
(only reads; C7 is skipped when the practice runs are absent, as in the released records).
Each check re-runs the plan's tests (results/PREREGISTRATION.md) on a different census or feature, so that a reviewer can
see what each result rests on. All are exploratory: the plan's verdicts stay those in REPORT.md.

  C1  movement or shape?       the fossil-record test (test 3) on the unchanged share alone, and on the moved units' mix alone
  C2  learning rate            test 3 on the 3 datasets trained at 0.01 in every network (text, physics, vision; chance 0.33)
  C3  training length          every test on each dataset's checkpoint nearest 1500 steps (text 50 %, vision 75 %, rest 100 %)
  C4  labels or parameters?    tests 3, 4a, 4b on each run's mean (and SD) of the 7 raw AGRNU parameters, not the labels
  C5  input range              every test with each curve read over a common input range (-2..2 and -5..5), not its own
  C6  turn rule                every test with turns of 10 % of the curve's range (the census: 5 %)
  C7  size of the lr mark      practice runs: census distance between learning rates 3x apart vs between datasets
The census labels are rebuilt from each unit's 7 parameters at the end of training with agrnu_census's own curve and turn
rule, re-written in numpy; at the census's own settings they reproduce the census (checked: 99.99 % of 37,960 units).
The parameters are read from each run's ckpt/final.pt (--params checkpoints, the default; needs torch) and rounded to
5 decimals, as the unreleased per-unit detail records store them (--params detail reads those records instead).

  python confound_checks.py [--archive E:\\AGRNUARCHIVE] [--out ...] [--perms 200]
Writes confound_checks*.csv and CONFOUND_CHECKS.md to --out (default agrnu_cross_arch\\results\\confound_checks).
Needs numpy, pandas, scikit-learn. About 10 minutes with 200 shuffles.
"""
import argparse, glob, itertools, json, os, time, warnings
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import balanced_accuracy_score
warnings.filterwarnings('ignore')

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument('--archive', default=str(HERE), help='the folder with agrnu_cross_arch and agrnu_morph')
ap.add_argument('--out', default=None)
ap.add_argument('--perms', type=int, default=200)
ap.add_argument('--params', choices=('checkpoints', 'detail'), default='checkpoints',
                help="where each unit's 7 parameters come from: the released checkpoints, or the unreleased per-unit detail records")
args = ap.parse_args()
XA, GR = Path(args.archive) / 'agrnu_cross_arch', Path(args.archive) / 'agrnu_morph'
OUT = Path(args.out) if args.out else XA / 'results' / 'confound_checks'; OUT.mkdir(parents=True, exist_ok=True)
NPERM = args.perms
DS = ['charlm', 'fsdd_digit', 'lorenz', 'mnist_rows', 'fourwave']; ARCH = ['seqnet', 'tf', 'tcn']
MAIN = dict(seqnet=('post-layer L1', 'post-layer L2'), tf=('MLP L1', 'MLP L2'), tcn=tuple(f'conv1d L{i}' for i in range(1, 7)))
SH = ['unchanged', 'V-rectifier', 'rising', 'falling', 'bump', 'wiggle']; LAB = SH[1:]
NAMES = ('tau', 'p', 'gain', 'a', 'b', 'gamma', 'c_raw'); INIT = dict(tau=0., p=0., gain=1., a=1e-2, b=0., gamma=1., c_raw=5.)
t_start = time.time()


# ---------------------------------------------------------------- agrnu_census's curve and turn rule, in numpy
def softplus(x): return np.where(x > 20, x, np.log1p(np.exp(np.minimum(x, 20)))).astype(np.float32)
def sigmoid(x): return (1 / (1 + np.exp(-x))).astype(np.float32)
def agrnu_curve(z, tau, p, gain, a, b, gamma, c_raw):
    z = (z * gamma).astype(np.float32); c = softplus(c_raw); zc = c * np.tanh(z / c)
    return (np.tanh((z - softplus(tau)) * softplus(p)) * sigmoid(z) * gain + np.tanh(a * z + b) * zc).astype(np.float32)
def zigzag(y, depth=0.05):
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
def curves(P, lo, hi, npts=401):
    t = np.linspace(0, 1, npts, dtype=np.float32); z = (lo[:, None] + (hi - lo)[:, None] * t[None, :]).astype(np.float32)
    P = P.astype(np.float32); y = agrnu_curve(z, *[P[:, i:i + 1] for i in range(7)])
    y0 = agrnu_curve(z, *[np.float32(INIT[k]) for k in NAMES]); return y, np.abs(y - y0).mean(1)


# ---------------------------------------------------------------- load
runs, cens = [], []
def load(root, path, source):
    d = root / 'runs' / path.replace('\\', '/')
    cfg = json.load(open(d / 'config.json')); cen = pd.read_csv(d / 'census.csv')
    arch, ds = cfg.get('arch', 'seqnet'), cfg.get('dataset', cfg['task'])
    meta = dict(source=source, run_id=cfg['run_id'], dataset=ds, arch=arch, loss=cfg['loss'], seed=int(cfg['seed']), lr=cfg['lr_net'])
    runs.append(dict(**meta, dir=str(d), private=str(root / 'private' / path.replace('\\', '/'))))
    cens.append(cen.assign(**meta, ckpt=(100 * cen.step / cfg['steps']).round().astype(int)))
for _, r in pd.read_csv(XA / 'manifest.csv').iterrows(): load(XA, r.path, 'new')
gm = pd.read_csv(GR / 'manifest.csv')
for _, r in gm[gm.task.isin(DS) & (gm.act == 'agrnu') & (gm['size'] == 50000) & (gm.status == 'done')].iterrows(): load(GR, r.path, 'grid')
R = pd.DataFrame(runs); A = pd.concat(cens, ignore_index=True)
A = A[[g in MAIN[a] for g, a in zip(A.group, A.arch)]].copy()
print(len(R), 'runs')
V = (A.groupby(['dataset', 'arch', 'loss', 'seed', 'lr', 'run_id', 'ckpt'])['shape'].value_counts(normalize=True).unstack(fill_value=0.0)
     .reindex(columns=SH, fill_value=0.0).reset_index())
V['n_units'] = A.groupby(['dataset', 'arch', 'loss', 'seed', 'lr', 'run_id', 'ckpt']).size().values
rows = []
MODULE = dict(seqnet=lambda g: f"act{g.split('L')[-1]}", tf=lambda g: f"blocks.{int(g.split('L')[-1]) - 1}.act",
              tcn=lambda g: f"layers.{int(g.split('L')[-1]) - 1}.act")      # census group -> the AGRNU module in the checkpoint
def final_params(r):
    """[(group, head, unit, 7 parameters)] of the compared units at the end of training, rounded to 5 decimals"""
    if args.params == 'detail':
        Dd = json.load(open(Path(r.private) / 'detail.json')); last = max(Dd['checkpoints'], key=lambda c: c['step'])
        return [(x['group'], x['head'], x['unit'], x['params']) for x in last['units'] if x['group'] in MAIN[r.arch]]
    import torch
    sd = torch.load(Path(r.dir) / 'ckpt' / 'final.pt', map_location='cpu', weights_only=True)
    out = []
    for g in MAIN[r.arch]:
        P = [sd[f'{MODULE[r.arch](g)}.{k}'].float().reshape(-1).tolist() for k in NAMES]
        out += [(g, 0, j, [round(float(v[j]), 5) for v in P]) for j in range(len(P[0]))]
    return out
for r in R.itertuples():                                                 # every compared unit's parameters, final checkpoint
    kk = A[(A.run_id == r.run_id) & (A.ckpt == 100)].set_index(['group', 'head', 'unit'])
    for g_, h_, u_, par in final_params(r):
        k = (g_, h_, u_)
        rows.append(dict(run_id=r.run_id, **dict(zip(NAMES, par)), used_lo=kk.loc[k, 'used_lo'], used_hi=kk.loc[k, 'used_hi'], shape0=kk.loc[k, 'shape']))
UT = pd.DataFrame(rows).merge(R[['run_id', 'dataset', 'arch', 'loss', 'seed', 'lr']], on='run_id')
Pm = UT[list(NAMES)].values
def relabel(lo, hi, depth=0.05, thr=0.1):
    y, mv = curves(Pm, np.asarray(lo, np.float32), np.asarray(hi, np.float32))
    return np.array(['unchanged' if m <= thr else zigzag(v, depth) for m, v in zip(mv, y)])
own = relabel(UT.used_lo, UT.used_hi); match = float(np.mean(own == UT.shape0.values))
print(len(UT), 'units; rebuilt labels = census for', f'{100 * match:.2f} %')
LBL = {'census (own input range, turns 5 %)': UT.shape0.values, 'turns 10 %': relabel(UT.used_lo, UT.used_hi, depth=0.10),
       'common range -2..2': relabel(np.full(len(UT), -2.0), np.full(len(UT), 2.0)),
       'common range -5..5': relabel(np.full(len(UT), -5.0), np.full(len(UT), 5.0))}
meta = UT.groupby('run_id')[['dataset', 'arch', 'loss', 'seed', 'lr']].first()
def share_table(labels):
    S = pd.crosstab(UT.run_id, labels, normalize='index').reindex(columns=SH, fill_value=0.0)
    T = meta.join(S).reset_index(); T['n_units'] = UT.groupby('run_id').size().reindex(T.run_id).values; T['ckpt'] = 100; return T
TAB = {n: share_table(l) for n, l in LBL.items()}
g = UT.groupby('run_id')[list(NAMES)]
PAR = meta.join(g.mean().add_prefix('mean_')).join(g.std().add_prefix('sd_')).reset_index()
PM, PMS = [f'mean_{k}' for k in NAMES], [f'mean_{k}' for k in NAMES] + [f'sd_{k}' for k in NAMES]
STEPCK = dict(charlm=50, mnist_rows=75, lorenz=100, fsdd_digit=100, fourwave=100)
VS = V[[c == STEPCK[d] for c, d in zip(V.ckpt, V.dataset)]].copy(); VS['ckpt'] = 100


# ---------------------------------------------------------------- the plan's tests, for any feature set
MODELS = {'logistic': lambda: make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000)),
          '1-NN': lambda: KNeighborsClassifier(n_neighbors=1, metric='manhattan')}
tv = lambda a, b: 0.5 * np.abs(np.asarray(a) - np.asarray(b)).sum()
def noise_tv(p, n, draws=2000, seed=1):                 # seeded per cell, so it does not depend on the order of the calls
    r = np.random.default_rng(seed); p = np.asarray(p, float); p = p / p.sum()
    a, b = r.multinomial(n, p, size=draws) / n, r.multinomial(n, p, size=draws) / n; return float(np.median(0.5 * np.abs(a - b).sum(1)))
def t1(Vt):
    rows = []
    for (ds, a, lo), g_ in Vt.groupby(['dataset', 'arch', 'loss']):
        X = g_[SH].values; d = [tv(X[i], X[j]) for i, j in itertools.combinations(range(len(X)), 2)]
        rows.append(dict(arch=a, ratio=np.median(d) / noise_tv(X.mean(0), int(g_.n_units.median()))))
    out = {}
    for a, g_ in pd.DataFrame(rows).groupby('arch'):
        med, top = g_.ratio.median(), g_.ratio.max(); out[a] = ('PASS' if med <= 1.5 and top <= 2.5 else 'PARTLY' if med <= 1.5 else 'FAIL', med, top)
    return out
def loao(D, feats, model='logistic', shuffle=None, target='dataset'):
    y = D[target].values.copy()
    if shuffle is not None:
        for a in ARCH: ix = np.where(D.arch.values == a)[0]; y[ix] = shuffle.permutation(y[ix])
    out = {}
    for a in ARCH:
        te = D.arch.values == a; m = MODELS[model]().fit(D[feats].values[~te], y[~te]); out[a] = balanced_accuracy_score(y[te], m.predict(D[feats].values[te]))
    return out
def t3(D, feats, perms=NPERM):
    out = {}
    for model in MODELS:
        obs = loao(D, feats, model); r = np.random.default_rng(3); null = [loao(D, feats, model, shuffle=r) for _ in range(perms)]
        for a in ARCH: out[(model, a)] = (obs[a], (1 + sum(n[a] >= obs[a] for n in null)) / (1 + perms))
    return out
def t4a(D, feats, perms=NPERM):
    out = {}
    for a in ARCH:
        Fa = D[D.arch == a]
        def run(yfun):
            ys, ps = [], []
            for ds, g_ in Fa.groupby('dataset'):
                y = yfun(g_); X, sd = g_[feats].values, g_.seed.values; p = np.empty(len(y), dtype=object)
                for s in np.unique(sd): te = sd == s; p[te] = MODELS['logistic']().fit(X[~te], y[~te]).predict(X[te])
                ys.append(y); ps.append(p)
            return balanced_accuracy_score(np.concatenate(ys), np.concatenate(ps))
        obs = run(lambda g_: g_.loss.values); r = np.random.default_rng(4); null = [run(lambda g_: r.permutation(g_.loss.values)) for _ in range(perms)]
        out[a] = (obs, (1 + sum(x >= obs for x in null)) / (1 + perms))
    return out
def t4b(D, feats, perms=NPERM):
    def run(r=None):
        yt, yp = {a: [] for a in ARCH}, {a: [] for a in ARCH}
        for ds, g_ in D.groupby('dataset'):
            y = g_.loss.values.copy()
            if r is not None:
                for a in ARCH: ix = np.where(g_.arch.values == a)[0]; y[ix] = r.permutation(y[ix])
            for a in ARCH:
                te = g_.arch.values == a; yt[a].append(y[te]); yp[a].append(MODELS['logistic']().fit(g_[feats].values[~te], y[~te]).predict(g_[feats].values[te]))
        return {a: balanced_accuracy_score(np.concatenate(yt[a]), np.concatenate(yp[a])) for a in ARCH}
    obs = run(); r = np.random.default_rng(5); null = [run(r) for _ in range(perms)]
    return {a: (obs[a], (1 + sum(x[a] >= obs[a] for x in null)) / (1 + perms)) for a in ARCH}
def diff(g_):
    m = g_.groupby(['dataset', 'loss'])[LAB].mean(); return (m.xs('cause', level='loss') - m.xs('trad', level='loss')).reindex(DS)
def t6(D):
    rf = diff(D[D.arch == 'seqnet']); return {a: np.corrcoef(rf.values.ravel(), diff(D[(D.arch == a) & D.seed.isin([1, 2, 3, 4])]).values.ravel())[0, 1] for a in ['tf', 'tcn']}


# ---------------------------------------------------------------- the checks
rows = []
def add(check, name, D, feats, shares=True):
    r3, r4, r4b = t3(D, feats), t4a(D, feats), t4b(D, feats)
    v1 = t1(D) if shares else {a: ('', np.nan, np.nan) for a in ARCH}; r6 = t6(D) if shares else {}
    for a in ARCH:
        rows.append(dict(check=check, variant=name, network=a, unchanged=D[D.arch == a].unchanged.mean() if shares else np.nan,
                         T1=v1[a][0], T1_ratio=v1[a][1], T3_logistic=r3[('logistic', a)][0], T3_p=r3[('logistic', a)][1],
                         T3_1NN=r3[('1-NN', a)][0], T3_1NN_p=r3[('1-NN', a)][1], T4a=r4[a][0], T4a_p=r4[a][1], T4b=r4b[a][0], T4b_p=r4b[a][1],
                         T6_r=r6.get(a, np.nan)))
    print(f'done: {check} {name} ({time.time() - t_start:.0f} s)', flush=True)
add('reference', 'census as in REPORT.md', TAB['census (own input range, turns 5 %)'], SH)
add('C3 training length', 'checkpoint nearest 1500 steps', VS, SH)
add('C4 labels or parameters', 'raw parameters: mean of 7', PAR, PM, shares=False)
add('C4 labels or parameters', 'raw parameters: mean + SD of 7', PAR, PMS, shares=False)
add('C5 input range', 'common range -2..2', TAB['common range -2..2'], SH)
add('C5 input range', 'common range -5..5', TAB['common range -5..5'], SH)
add('C6 turn rule', 'turns 10 %', TAB['turns 10 %'], SH)
CHK = pd.DataFrame(rows); CHK.to_csv(OUT / 'confound_checks_tests.csv', index=False)

F = TAB['census (own input range, turns 5 %)'].copy(); MOV = [f'moved {s}' for s in LAB]
F[MOV] = F[LAB].values / np.clip(1 - F['unchanged'].values[:, None], 1e-9, None)
C1 = []
for name, feats in (('all 6 shares (test 3)', SH), ('unchanged share only', ['unchanged']), ("moved units' mix only (5 shares)", MOV)):
    r3 = t3(F, feats)
    for a in ARCH: C1.append(dict(features=name, held_out=a, logistic=r3[('logistic', a)][0], p=r3[('logistic', a)][1], nn1=r3[('1-NN', a)][0], nn1_p=r3[('1-NN', a)][1]))
C1 = pd.DataFrame(C1); C1.to_csv(OUT / 'confound_checks_C1_movement_or_shape.csv', index=False); print('done: C1', flush=True)

same = [ds for ds in DS if (R[R.dataset == ds].lr == 0.01).all()]
C2 = []
Fm = F.merge(PAR[['run_id'] + PMS], on='run_id')
for name, D, feats in (('census (own range)', F, SH), ("moved units' mix only", F, MOV), ('common range -5..5', TAB['common range -5..5'], SH),
                       ('raw parameters: mean + SD', Fm, PMS)):
    r3 = t3(D[D.dataset.isin(same)], feats)
    for a in ARCH: C2.append(dict(features=name, held_out=a, logistic=r3[('logistic', a)][0], p=r3[('logistic', a)][1], nn1=r3[('1-NN', a)][0], nn1_p=r3[('1-NN', a)][1]))
C2 = pd.DataFrame(C2); C2.to_csv(OUT / 'confound_checks_C2_same_learning_rate.csv', index=False); print('done: C2', same, flush=True)

pr = []
for dn in glob.glob(str(XA / 'practice' / 'runs' / '**' / 'DONE'), recursive=True):
    d = Path(dn).parent; cfg = json.load(open(d / 'config.json')); cen = pd.read_csv(d / 'census.csv')
    cen = cen[(cen.step == cen.step.max()) & cen.group.isin(MAIN[cfg['arch']])]
    pr.append(dict(dataset=cfg['dataset'], arch=cfg['arch'], loss=cfg['loss'], lr=cfg['lr_net'], **cen['shape'].value_counts(normalize=True).reindex(SH, fill_value=0.0).to_dict()))
if pr:
    Pq = pd.DataFrame(pr); lr_d, ds_d = [], []
    for _, g_ in Pq.groupby(['dataset', 'arch', 'loss']):
        X = g_.sort_values('lr')[SH].values; lr_d += [tv(X[i], X[i + 1]) for i in range(len(X) - 1)]
    for _, g_ in Pq[Pq.lr.isin([0.001, 0.003, 0.01])].groupby(['arch', 'loss', 'lr']):
        X = g_[SH].values; ds_d += [tv(X[i], X[j]) for i in range(len(X)) for j in range(i + 1, len(X))]
    C7 = pd.DataFrame([dict(comparison='learning rate 3x apart (same dataset, network, loss)', median_distance=np.median(lr_d), pairs=len(lr_d)),
                       dict(comparison='another dataset (same learning rate, network, loss)', median_distance=np.median(ds_d), pairs=len(ds_d))])
    C7.to_csv(OUT / 'confound_checks_C7_practice_runs.csv', index=False)
else:
    C7 = None; print('C7 skipped: no practice runs under', XA / 'practice', flush=True)


# ---------------------------------------------------------------- the report's tables
def pv(x): return f'{x:.3f}'.rstrip('0').rstrip('.') if x >= 0.0005 else f'{x:.1e}'
def md(df):
    cols = list(df.columns); out = ['| ' + ' | '.join(cols) + ' |', '|' + '---|' * len(cols)]
    for _, r in df.iterrows(): out.append('| ' + ' | '.join(f'{v:.2f}' if isinstance(v, float) and not np.isnan(v) else ('' if isinstance(v, float) else str(v)) for v in r.values) + ' |')
    return '\n'.join(out)
T = CHK.copy()
T['test 1'] = [f'{a} ({b:.2f})' if a else '' for a, b in zip(T.T1, T.T1_ratio)]
for k in ('T3_logistic', 'T4a', 'T4b'): T[k] = [f'{v:.2f} (p {pv(p)})' for v, p in zip(T[k], T[k.split('_')[0] + '_p'] if k != 'T3_logistic' else T.T3_p)]
T['T3_1NN'] = [f'{v:.2f} (p {pv(p)})' for v, p in zip(T.T3_1NN, T.T3_1NN_p)]
T = T[['check', 'variant', 'network', 'unchanged', 'test 1', 'T3_logistic', 'T3_1NN', 'T4a', 'T4b', 'T6_r']].rename(columns={
    'T3_logistic': 'test 3 logistic', 'T3_1NN': 'test 3 1-NN', 'T4a': 'test 4a', 'T4b': 'test 4b', 'T6_r': 'test 6 r'})
def fmt(df):
    d = df.copy()
    for k in ('logistic', 'nn1'): d[k] = [f'{v:.2f} (p {pv(p)})' for v, p in zip(d[k], d[k + '_p'] if k == 'nn1' else d.p)]
    return d.drop(columns=['p', 'nn1_p']).rename(columns={'logistic': 'logistic', 'nn1': '1-NN'})
open(OUT / 'CONFOUND_CHECKS_TABLES.md', 'w', encoding='utf-8').write(
    '# Confound checks: tables (written by confound_checks.py)\n\n'
    f'Census labels rebuilt from saved parameters match the census for {100 * match:.2f} % of {len(UT)} units.\n\n'
    '## Every test under each variant\n\n' + md(T) + '\n\n'
    '## C1: movement level or shape? (test 3, chance 0.20)\n\n' + md(fmt(C1)) + '\n\n'
    f'## C2: only the datasets trained at 0.01 in every network ({", ".join(same)}; chance {1 / len(same):.2f})\n\n' + md(fmt(C2)) + '\n\n'
    '## C7: size of the learning rate\'s mark (practice runs, seed 99, 25 % of the steps)\n\n'
    + (md(C7) if C7 is not None else 'Not run: the practice runs are not part of the released records.') + '\n')
print('written to', OUT, f'({time.time() - t_start:.0f} s)')
