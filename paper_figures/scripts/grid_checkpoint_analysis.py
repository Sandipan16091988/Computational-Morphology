"""Checkpoint analysis of the finished 385-run AGRNU morphology grid.

Reads manifest.csv, every AGRNU / frozen-AGRNU census.csv and results/runs_summary.csv,
and writes the census, reproducibility, four-axes and performance tables plus three figures:
grid_census_evolution.png, grid_census_axes.png and grid_performance.png.

Default layout (script kept in agrnu_morph/results):
    python grid_checkpoint_analysis.py
Other layouts:
    python grid_checkpoint_analysis.py --archive E:/AGRNUARCHIVE/agrnu_morph --out some/folder

Needs numpy, pandas, scipy and matplotlib. Takes under a minute.
"""
import argparse, itertools, os
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt, matplotlib.transforms as mtr
from matplotlib.ticker import FixedLocator, NullLocator, FuncFormatter

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument('--archive', default=str(HERE.parent), help='agrnu_morph folder (holds manifest.csv, runs/, results/runs_summary.csv)')
ap.add_argument('--out', default=str(HERE), help='folder for the tables; figures go to its figures/ subfolder')
args = ap.parse_args()
B, OUT = Path(args.archive), Path(args.out); FIG = OUT / 'figures'; FIG.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({'font.size': 9, 'axes.titlesize': 9, 'axes.labelsize': 9, 'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 8,
                     'axes.titlelocation': 'left', 'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False,
                     'xtick.direction': 'out', 'ytick.direction': 'out', 'savefig.dpi': 400, 'savefig.bbox': 'tight', 'pdf.fonttype': 42})

# ---------------------------------------------------------------- 1. census of every AGRNU and frozen-AGRNU run
man = pd.read_csv(B / 'manifest.csv'); man['path'] = man.path.str.replace('\\', '/', regex=False)
rows = []
for _, r in man[man.act.isin(['agrnu', 'agrnu_frozen'])].iterrows():
    d = pd.read_csv(B / 'runs' / r.path / 'census.csv')
    d['task'], d['act'], d['size'], d['loss'], d['seed'], d['run'] = r.task, r.act, int(r['size']), r.loss, int(r.seed), r.path
    d['ckpt'] = (100 * d.step / int(r.steps)).round().astype(int)
    rows.append(d)
C = pd.concat(rows, ignore_index=True)
C['utype'] = np.where(C.group.str.startswith('post'), 'post-layer', 'attention')
fz = C[C.act == 'agrnu_frozen']
print(f'{len(C)} unit records; frozen AGRNU: {len(fz)} records, share unchanged {(fz["shape"] == "unchanged").mean():.4f}, largest move {fz.moved.max()}')

SH = ['unchanged', 'V-rectifier', 'rising', 'falling', 'bump', 'wiggle']
A = C[C.act == 'agrnu'].copy()
KEY = ['task', 'size', 'loss', 'seed']
def shares(d, by):
    t = d.groupby(by)['shape'].value_counts(normalize=True).unstack(fill_value=0.0); return t.reindex(columns=SH, fill_value=0.0)
V = shares(A, KEY + ['utype', 'ckpt'])
N = A.groupby(KEY + ['utype', 'ckpt']).size().reindex(V.index)
rng = np.random.default_rng(0)
def tv(a, b): return 0.5 * float(np.abs(np.asarray(a) - np.asarray(b)).sum())
def noise_tv(p, n, draws=500):
    p = np.asarray(p, float); p = p / p.sum()
    a, b = rng.multinomial(n, p, size=draws) / n, rng.multinomial(n, p, size=draws) / n; return float(np.median(0.5 * np.abs(a - b).sum(1)))
att = 100 - 100 * V.xs(('attention',), level=['utype'])['unchanged']

# ---------------------------------------------------------------- 2. seeds against sampling noise, every checkpoint
rows = []
for (t, s, lo, ck), g in V.xs('post-layer', level='utype').groupby(level=['task', 'size', 'loss', 'ckpt']):
    if ck == 0 or len(g) < 2: continue
    X = g.values; d = [tv(X[i], X[j]) for i, j in itertools.combinations(range(len(X)), 2)]
    n = int(np.median(N.xs('post-layer', level='utype').loc[g.index]))
    nz = noise_tv(X.mean(0), n); rows.append(dict(task=t, size=s, loss=lo, ckpt=ck, n_seeds=len(X), n_units=n, seed_tv=np.median(d), noise_tv=nz, ratio=np.median(d) / nz))
RC = pd.DataFrame(rows); RC.to_csv(OUT / 'census_seed_reproducibility_by_checkpoint.csv', index=False)
print('seed distance / noise, median by checkpoint:', RC.groupby('ckpt').ratio.median().round(3).to_dict())

# ---------------------------------------------------------------- 3. the four axes: pair distances and closest-run tests
PF = V.xs(('post-layer', 100), level=['utype', 'ckpt'])
NP = N.xs(('post-layer', 100), level=['utype', 'ckpt'])
idx = list(PF.index); X = PF.values; pairs = []
for i, j in itertools.combinations(range(len(idx)), 2):
    (t1, s1, l1, e1), (t2, s2, l2, e2) = idx[i], idx[j]
    same = (t1 == t2, s1 == s2, l1 == l2)
    if same == (True, True, True): rel = 'other seed'
    elif same == (True, False, True) and l1 == 'cause': rel = f'other size (x{max(s1, s2) / min(s1, s2):g})'
    elif same == (True, True, False): rel = 'other loss'
    elif same == (False, True, True): rel = 'other task, both speech' if {t1, t2} == {'fsdd_digit', 'fsdd_speaker'} else 'other task, other modality'
    else: continue
    pairs.append(dict(rel=rel, tv=tv(X[i], X[j]), a=idx[i], b=idx[j]))
TP = pd.DataFrame(pairs)
TP['task'] = [a[0] if a[0] == b[0] else 'x' for a, b in zip(TP.a, TP.b)]
_ = [noise_tv(g.values.mean(0), int(NP.loc[g.index].median())) for _, g in PF.groupby(level=['task', 'size', 'loss']) if len(g) > 1]  # kept so the random draws match the original run
def nearest(Vsub, label_of, allowed=lambda a, b: True):
    ix = list(Vsub.index); Xs = Vsub.values; D = 0.5 * np.abs(Xs[:, None] - Xs[None]).sum(-1)
    ok = np.array([[i != j and allowed(ix[i], ix[j]) for j in range(len(ix))] for i in range(len(ix))]); D[~ok] = np.inf
    lab = [label_of(k) for k in ix]; hit = [lab[int(np.argmin(D[i]))] == lab[i] for i in range(len(ix))]
    chance = [np.mean([lab[j] == lab[i] for j in range(len(ix)) if ok[i, j]]) for i in range(len(ix))]
    return np.mean(hit), np.mean(chance), len(ix)
cause = PF.xs('cause', level='loss', drop_level=False)
tests = [('task (any AGRNU run, all sizes and both losses)', PF, lambda k: k[0], lambda a, b: True),
         ('task (only runs of another size)', cause, lambda k: k[0], lambda a, b: a[1] != b[1]),
         ('size (within the same task, cause loss)', cause, lambda k: k[1], lambda a, b: a[0] == b[0]),
         ('loss (within the same task, 50K)', PF.xs(50_000, level='size', drop_level=False), lambda k: k[2], lambda a, b: a[0] == b[0])]
NN = {name: nearest(Vs, lab, al) for name, Vs, lab, al in tests}
pd.DataFrame([dict(test=k, observed=h, chance=c, runs=n) for k, (h, c, n) in NN.items()]).to_csv(OUT / 'census_closest_run_tests.csv', index=False)
TP.assign(a=TP.a.astype(str), b=TP.b.astype(str)).to_csv(OUT / 'census_axis_pair_distances.csv', index=False)
noise_all = []
for _, g in PF.groupby(level=['task', 'size', 'loss']):
    if len(g) < 2: continue
    p = g.values.mean(0); n = int(NP.loc[g.index].median()); p = p / p.sum()
    noise_all += list(0.5 * np.abs(rng.multinomial(n, p, size=200) / n - rng.multinomial(n, p, size=200) / n).sum(1))
noise_all = np.array(noise_all)
print('median distance: noise', round(float(np.median(noise_all)), 3), '|', TP.groupby('rel').tv.median().round(3).to_dict())
print('closest-run tests:', {k: (round(h, 2), round(c, 2)) for k, (h, c, n) in NN.items()})

# ---------------------------------------------------------------- 4. census tables
TASKS = ['charlm', 'fsdd_digit', 'fsdd_speaker', 'lorenz', 'mnist_rows', 'fourwave']
TN = {'charlm': 'Text\n(charlm)', 'fsdd_digit': 'Speech digit\n(FSDD)', 'fsdd_speaker': 'Speaker\n(FSDD)', 'lorenz': 'Physics\n(Lorenz)',
      'mnist_rows': 'Vision\n(MNIST rows)', 'fourwave': 'Cross-modal\n(fourwave)'}
TNs = {t: v.replace('\n', ' ') for t, v in TN.items()}
def fold(df):
    d = df.copy(); d['bump or wiggle'] = d.pop('bump') + d.pop('wiggle'); return d * 100
PFf = fold(PF)
T1 = PFf.groupby(['task', 'size', 'loss']).mean().round(1)
pl = A[A.utype == 'post-layer']
units = pl[pl.ckpt == 100].groupby(KEY).size().groupby(['task', 'size', 'loss']).agg(['min', 'max'])
T1['units per run'] = [f'{a}' if a == b else f'{a}-{b}' for a, b in zip(units['min'], units['max'])]
T1 = T1[['unchanged', 'V-rectifier', 'rising', 'falling', 'bump or wiggle', 'units per run']].reset_index()
T1['task'] = T1.task.map(TNs); T1['size'] = (T1['size'] // 1000).astype(str) + 'K'
T1.to_csv(OUT / 'grid_final_census_postlayer.csv', index=False)
ev = pl[(pl['size'] == 50000) & (pl.loss == 'cause')].groupby(['task', 'seed', 'ckpt'])['shape'].apply(lambda s: 100 * (s == 'unchanged').mean()).rename('u').reset_index()
T2 = ev.groupby(['task', 'ckpt']).u.mean().unstack('ckpt').drop(columns=0, errors='ignore').round(1)
T2.columns = [f'{c}%' for c in T2.columns]; T2.index = [TNs[t] for t in T2.index]; T2.to_csv(OUT / 'grid_unchanged_by_checkpoint_50K.csv')
at = A[(A.utype == 'attention') & (A.ckpt == 100) & (A.loss == 'cause')]
T5 = at.groupby(['task', 'size'])['shape'].apply(lambda s: 100 - 100 * (s == 'unchanged').mean()).unstack('size').round(1)
T5.columns = [f'{c // 1000}K' for c in T5.columns]; T5.index = [TNs[t] for t in T5.index]; T5.to_csv(OUT / 'grid_attention_moved_final.csv')
print('unchanged share by checkpoint, 50K:'); print(T2.to_string())

# ---------------------------------------------------------------- 5. performance and parameter efficiency
R = pd.read_csv(B / 'results' / 'runs_summary.csv')
PRIMARY = {'charlm': ('val_bpc_clean', 'lower'), 'fourwave': ('future_n05', 'higher'), 'fsdd_digit': ('test_acc_clean', 'higher'),
           'fsdd_speaker': ('test_acc_clean', 'higher'), 'lorenz': ('next_r2_clean', 'higher'), 'mnist_rows': ('test_acc_clean', 'higher')}
R['metric'] = [r[PRIMARY[r.task][0]] for _, r in R.iterrows()]
rows = []
for (t, lo), g in R[R['size'] == 50_000].groupby(['task', 'loss']):
    a = g[g.act == 'agrnu'].metric.values; sgn = -1 if PRIMARY[t][1] == 'lower' else 1
    for other in ('agrnu_frozen', 'gelu', 'silu', 'mish'):
        b = g[g.act == other].metric.values
        if len(b): rows.append(dict(task=t, loss=lo, vs=other, agrnu=a.mean(), other=b.mean(), agrnu_better_by=sgn * (a.mean() - b.mean()), p_welch=stats.ttest_ind(a, b, equal_var=False).pvalue))
pd.DataFrame(rows).to_csv(OUT / 'performance_50k_comparisons.csv', index=False)
S = R[(R.loss == 'cause') & R.act.isin(['agrnu', 'gelu']) & (R.task != 'fsdd_speaker')]
ss = S.groupby(['task', 'act', 'size']).agg(n_params=('n_params', 'mean'), metric=('metric', 'mean'), sd=('metric', 'std'), n=('metric', 'size')).reset_index()
ss.to_csv(OUT / 'performance_size_sweep.csv', index=False)
eff = []
for t, g in ss.groupby('task'):
    lower = PRIMARY[t][1] == 'lower'
    ge = g[g.act == 'gelu'].sort_values('n_params'); ag = g[g.act == 'agrnu'].sort_values('n_params')
    y = ge.metric.values * (-1 if lower else 1); lx = np.log10(ge.n_params.values)
    for _, a in ag.iterrows():
        target = a.metric * (-1 if lower else 1)
        if target <= y[0]: need, ratio = 'GELU at 10K already matches', np.nan
        elif target > y.max(): need, ratio = 'not reached by GELU at 100K', np.nan
        else:
            k = int(np.argmax(y >= target)); v = 10 ** (lx[k - 1] + (target - y[k - 1]) * (lx[k] - lx[k - 1]) / (y[k] - y[k - 1]))
            need, ratio = f'{v:,.0f}', v / a.n_params
        eff.append(dict(task=t, agrnu_size=int(a['size']), agrnu_params=int(a.n_params), agrnu_metric=round(a.metric, 4), gelu_params_to_match=need, ratio=ratio))
pd.DataFrame(eff).to_csv(OUT / 'parameter_efficiency.csv', index=False)
rows = []
for (t, s_), g in S.groupby(['task', 'size']):
    a = g[g.act == 'agrnu'].metric.values; b = g[g.act == 'gelu'].metric.values
    if len(b) == 0: continue
    sgn = -1 if PRIMARY[t][1] == 'lower' else 1
    rows.append(dict(task=t, size=s_, agrnu=a.mean(), gelu=b.mean(), agrnu_ahead_by=sgn * (a.mean() - b.mean()), p=stats.ttest_ind(a, b, equal_var=False).pvalue))
SZ = pd.DataFrame(rows); SZ.to_csv(OUT / 'performance_size_sweep_tests.csv', index=False)
g = S[(S.task == 'charlm') & (S.act == 'gelu')].groupby('size').agg(p=('n_params', 'mean'), m=('metric', 'mean'))
b1, b0 = np.polyfit(np.log10(g.p), g.m, 1)
for s_ in (50_000, 100_000):
    a = S[(S.task == 'charlm') & (S.act == 'agrnu') & (S['size'] == s_)]; need = 10 ** ((a.metric.mean() - b0) / b1)
    print(f'text {s_ // 1000}K: AGRNU {a.metric.mean():.3f} bpc; GELU fit ({b0:.3f} {b1:+.3f} log10 params) needs {need:,.0f} params, {need / a.n_params.mean():.2f}x (extrapolated)')

# ---------------------------------------------------------------- 6. figures
SHC = {'V-rectifier': '#0072B2', 'rising': '#E69F00', 'falling': '#009E73', 'bump or wiggle': '#CC79A7', 'unchanged': '#8C8C8C'}
SHM = {'V-rectifier': 'o', 'rising': '^', 'falling': 'v', 'bump or wiggle': 's', 'unchanged': 'x'}
SIZES = [5000, 10000, 20000, 50000, 100000]; SZC = dict(zip(SIZES, ['#c6dbef', '#9ecae1', '#4292c6', '#2171b5', '#08306b'])); SZM = dict(zip(SIZES, 'osD^v'))
def letter(fig, x, y, s): fig.text(x, y, s, fontsize=10, fontweight='bold', va='top')

# Figure 1: census through training
Pe = fold(V.xs(('post-layer',), level=['utype']).xs((50_000, 'cause'), level=['size', 'loss'])).reset_index()
Am = att.xs('cause', level='loss').reset_index().rename(columns={'unchanged': 'moved'})
fig, axes = plt.subplots(2, 6, figsize=(7.0, 4.9))
L, gap = 0.085, 0.01; W = (0.99 - L - 5 * gap) / 6
for i, (y0, hh) in enumerate(((0.555, 0.235), (0.10, 0.235))):
    for j in range(6): axes[i, j].set_position([L + j * (W + gap), y0, W, hh])
xs = [0, 10, 25, 50, 75, 100]
for j, t in enumerate(TASKS):
    a, b = axes[0, j], axes[1, j]; d = Pe[Pe.task == t]
    for k, (sh, col) in enumerate(SHC.items()):
        a.scatter(d.ckpt + (k - 2) * 0.9, d[sh], s=3, color=col, alpha=0.35, lw=0, zorder=1)
        m = d.groupby('ckpt')[sh].mean(); a.plot(m.index, m.values, color=col, marker=SHM[sh], ms=3, lw=1.2, zorder=3, label=sh, mfc='white' if sh == 'unchanged' else col)
    a.set_title(TN[t], fontsize=8); a.set_ylim(-3, 103)
    for s_ in SIZES:
        gg = Am[(Am.task == t) & (Am['size'] == s_)]
        if gg.empty: continue
        b.scatter(gg.ckpt, gg.moved, s=3, color=SZC[s_], alpha=0.4, lw=0, zorder=1)
        m = gg.groupby('ckpt').moved.mean(); b.plot(m.index, m.values, color=SZC[s_], marker=SZM[s_], ms=3, lw=1.2, label=f'{s_ // 1000}K')
    b.set_ylim(-2, 66)
    for ax in (a, b): ax.set_xlim(-6, 106); ax.set_xticks(xs); ax.set_xticklabels(['0', '', '25', '50', '75', '100'])
    if j: a.tick_params(labelleft=False); b.tick_params(labelleft=False)
axes[0, 0].set_ylabel('Post-layer units (%)'); axes[1, 0].set_ylabel('Attention units\nthat moved (%)')
axes[0, 2].set_xlabel('Training done (%)'); axes[1, 2].set_xlabel('Training done (%)')
fig.text(L, 0.995, 'Post-layer units take most of their shapes in the first quarter of training; only text has settled\nby mid-training, the other tasks still change after it (50K, cause-side objective, 5 seeds)', ha='left', va='top')
fig.text(L, 0.44, 'Few attention units move except in text; larger models move fewer (not vision)', ha='left', va='top')
h, l = axes[0, 0].get_legend_handles_labels(); fig.legend(h, l, loc='upper left', bbox_to_anchor=(L - 0.012, 0.915), ncol=5, fontsize=8, handlelength=1.6, columnspacing=1.2)
h, l = axes[1, 0].get_legend_handles_labels(); fig.legend(h, l, loc='upper left', bbox_to_anchor=(L - 0.012, 0.41), ncol=5, fontsize=8, handlelength=1.6, columnspacing=1.2)
letter(fig, 0.0, 0.995, 'a'); letter(fig, 0.0, 0.44, 'b')
fig.savefig(FIG / 'grid_census_evolution.png'); plt.close(fig)

# Figure 2: the four axes
STK = ['V-rectifier', 'rising', 'falling', 'bump or wiggle', 'unchanged']; SC2 = {**SHC, 'unchanged': '#D9D9D9'}
CONDS = [(s_, 'cause') for s_ in SIZES] + [(50_000, 'trad')]
def cond_label(s_, lo): return f'{s_ // 1000}K' if lo == 'cause' else 'trad\n50K'
grp = {'Sampling noise alone': noise_all, 'Other seed': TP[TP.rel == 'other seed'].tv,
       'Other size, 2-2.5x': TP[TP.rel.isin(['other size (x2)', 'other size (x2.5)'])].tv, 'Other size, 4-5x': TP[TP.rel.isin(['other size (x4)', 'other size (x5)'])].tv,
       'Other size, 10-20x': TP[TP.rel.isin(['other size (x10)', 'other size (x20)'])].tv, 'Other objective': TP[TP.rel == 'other loss'].tv,
       'Other task, same audio': TP[TP.rel == 'other task, both speech'].tv, 'Other task, other modality': TP[TP.rel == 'other task, other modality'].tv}
names = list(grp)[::-1]; vals = [np.asarray(grp[k]) for k in names]
lab = ['Task', 'Task, other size only', 'Size, same task', 'Objective, same task (50K)']
fig = plt.figure(figsize=(6.85, 7.3))
axA1 = fig.add_axes([0.085, 0.735, 0.80, 0.155]); axA2 = fig.add_axes([0.085, 0.49, 0.80, 0.155])
axB = fig.add_axes([0.245, 0.065, 0.39, 0.25]); axC = fig.add_axes([0.80, 0.065, 0.185, 0.25])
for ax, row in ((axA1, ['charlm', 'fsdd_digit', 'fsdd_speaker']), (axA2, ['lorenz', 'mnist_rows', 'fourwave'])):
    x, ticks, mids = 0.0, [], {}
    for t in row:
        st = x
        for s_, lo in CONDS:
            if (t, s_, lo) not in PFf.droplevel('seed').index: continue
            gg = PFf.loc[(t, s_, lo)]
            if lo == 'trad': x += 0.8
            c0 = x
            for sd, rr in gg.iterrows():
                bot = 0
                for sh in STK: ax.bar(x, rr[sh], bottom=bot, width=0.85, color=SC2[sh], lw=0); bot += rr[sh]
                x += 1
            ticks.append(((c0 + x - 1) / 2, cond_label(s_, lo))); x += 0.6
        mids[t] = (st + x - 1.6) / 2; x += 2.0
    ax.set_xlim(-0.8, x - 2.2); ax.set_ylim(0, 100); ax.set_ylabel('Post-layer\nunits (%)')
    ax.set_xticks([p for p, _ in ticks]); ax.set_xticklabels([l for _, l in ticks]); ax.tick_params(axis='x', length=0)
    tr = mtr.blended_transform_factory(ax.transData, ax.transAxes)
    for t, m in mids.items(): ax.text(m, -0.36, TNs[t], transform=tr, ha='center', va='top', fontsize=8)
h = [plt.Rectangle((0, 0), 1, 1, color=SC2[s]) for s in STK]
fig.legend(h, STK, loc='upper left', bbox_to_anchor=(0.075, 0.945), ncol=5, fontsize=8, handlelength=1.2, columnspacing=1.2)
fig.text(0.085, 0.995, 'Each task keeps its own census at every size; it drifts with size and shifts with the objective\n(final checkpoint, one bar per seed; cause-side objective unless marked trad)', ha='left', va='top')
bpk = dict(positions=range(len(names)), widths=0.55, showfliers=False, patch_artist=True, medianprops=dict(color='black', lw=1.4), whiskerprops=dict(lw=0.8), capprops=dict(lw=0.8))
try: bp = axB.boxplot(vals, orientation='horizontal', **bpk)   # matplotlib 3.10 and later
except TypeError: bp = axB.boxplot(vals, vert=False, **bpk)    # older matplotlib
for k, b_ in zip(names, bp['boxes']):
    b_.set_facecolor('#EFEFEF' if k.startswith('Sampling') else 'white'); b_.set_edgecolor('#4D4D4D'); b_.set_lw(0.8); b_.set_hatch('////' if k.startswith('Sampling') else '')
r2 = np.random.default_rng(3)
for i, (k, v) in enumerate(zip(names, vals)):
    if not k.startswith('Sampling'): axB.scatter(v, i + r2.uniform(-0.2, 0.2, len(v)), s=2, color='#4D4D4D', alpha=0.25, lw=0, zorder=1)
axB.set_yticks(range(len(names))); axB.set_yticklabels(names); axB.set_xlim(-0.01, 0.8); axB.set_ylim(-0.6, len(names) - 0.4)
axB.set_xlabel('Census distance (total variation)')
axB.set_title('Seeds differ by about sampling noise;\nsize, objective and task move it further')
axB.text(0.98, 0.98, '\u2190 lower = more alike', transform=axB.transAxes, ha='right', va='top', fontsize=8, color='#6B6B6B')
for i, (k, (hh, ch, n)) in enumerate(NN.items()):
    axC.plot([ch, hh], [i, i], color='#BDBDBD', lw=1, zorder=1)
    axC.scatter(hh, i, s=22, color='#252525', zorder=3, label='observed' if i == 0 else None)
    axC.scatter(ch, i, s=22, facecolor='white', edgecolor='#252525', lw=1, zorder=3, label='chance' if i == 0 else None)
axC.set_yticks(range(4)); axC.set_yticklabels(lab); axC.set_ylim(3.6, -1.1); axC.set_xlim(0, 1); axC.set_xlabel('Closest run shares it')
axC.set_title('Nearest runs share task,\nsize and objective')
axC.legend(loc='upper left', fontsize=7, ncol=2, handletextpad=0.2, columnspacing=0.6, borderaxespad=0.1, bbox_to_anchor=(-0.05, 1.0))
letter(fig, 0.0, 0.995, 'a'); letter(fig, 0.0, 0.375, 'b'); letter(fig, 0.665, 0.375, 'c')
fig.savefig(FIG / 'grid_census_axes.png'); plt.close(fig)

# Figure 3: performance
def err(t, v): return v if t == 'charlm' else 1 - v
YN = {'charlm': 'bits per char', 'fsdd_digit': 'test error', 'fsdd_speaker': 'test error', 'lorenz': '1 - R\u00b2 next state', 'mnist_rows': 'test error', 'fourwave': '1 - R\u00b2 future'}
ACT = ['agrnu', 'agrnu_frozen', 'gelu', 'silu', 'mish']; AN = {'agrnu': 'AGRNU', 'agrnu_frozen': 'frozen', 'gelu': 'GELU', 'silu': 'SiLU', 'mish': 'Mish'}
AC = {'agrnu': '#0072B2', 'agrnu_frozen': '#56B4E9', 'gelu': '#4D4D4D', 'silu': '#8C8C8C', 'mish': '#B0B0B0'}
sizes_tasks = ['charlm', 'fsdd_digit', 'lorenz', 'mnist_rows', 'fourwave']
def log_ticks(ax):
    lo, hi = ax.get_ylim(); Lg, Hg = np.log10(lo), np.log10(hi)
    def pick(ms): return sorted({round(m * 10 ** k, 10) for k in range(-5, 2) for m in ms if lo <= m * 10 ** k <= hi and (np.log10(m * 10 ** k) - Lg) / (Hg - Lg) > 0.07})
    cand = pick((1, 2, 5))
    if len(cand) < 3: cand = pick((1, 2, 3, 4, 5, 6, 8))
    if len(cand) > 4: cand = [cand[int(round(i))] for i in np.linspace(0, len(cand) - 1, 4)]
    ax.yaxis.set_major_locator(FixedLocator(cand)); ax.yaxis.set_minor_locator(NullLocator()); ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}'))
fig, axes = plt.subplots(2, 6, figsize=(7.0, 5.6))
X0, DX, W = 0.085, 0.157, 0.098
for i, (y0, hh) in enumerate(((0.585, 0.215), (0.085, 0.235))):
    for j in range(6): axes[i, j].set_position([X0 + j * DX, y0, W, hh])
axes[0, 5].set_axis_off()
for j, t in enumerate(sizes_tasks):
    ax = axes[0, j]
    for act_, mk, ls in (('agrnu', 'o', '-'), ('gelu', 's', '--')):
        gg = S[(S.task == t) & (S.act == act_)]
        ax.scatter(gg.n_params, err(t, gg.metric), s=4, color=AC[act_], alpha=0.4, lw=0, zorder=1)
        m = gg.groupby('size').agg(p=('n_params', 'mean'), e=('metric', lambda v: err(t, v.mean())))
        ax.plot(m.p, m.e, color=AC[act_], marker=mk, ms=3.5, lw=1.3, ls=ls, label=AN[act_], zorder=3)
    ax.set_xscale('log'); ax.xaxis.set_major_locator(FixedLocator([5e3, 1e4, 2e4, 5e4, 1e5])); ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: {5e3: '5k', 2e4: '20k', 1e5: '100k'}.get(v, ''))); ax.set_xlim(4e3, 1.3e5)
    if t != 'charlm': ax.set_yscale('log')
    ax.margins(y=0.08)
    if t != 'charlm': log_ticks(ax)
    ax.set_title(TN[t].split('\n')[0] + '\n' + YN[t], fontsize=8)
axes[0, 2].set_xlabel('Parameters (log scale)')
h, l = axes[0, 0].get_legend_handles_labels(); axes[0, 5].legend(h, l, loc='center left', fontsize=8, handlelength=2.2, borderaxespad=0)
axes[0, 0].set_ylabel('Error (lower = better)')
for j, t in enumerate(TASKS):
    ax = axes[1, j]; gg = R[(R.task == t) & (R['size'] == 50_000)]
    for k, act_ in enumerate(ACT):
        for lo, dx, fill in (('cause', -0.16, True), ('trad', 0.16, False)):
            v = err(t, gg[(gg.act == act_) & (gg.loss == lo)].metric.values)
            if len(v) == 0: continue
            jx = k + dx + np.random.default_rng(k).uniform(-0.06, 0.06, len(v))
            ax.scatter(jx, v, s=7, facecolor=AC[act_] if fill else 'white', edgecolor=AC[act_], lw=0.8, zorder=2)
            ax.plot([k + dx - 0.12, k + dx + 0.12], [np.median(v)] * 2, color='black', lw=1.3, zorder=3)
    if t not in ('charlm', 'fsdd_speaker'): ax.set_yscale('log')
    ax.margins(y=0.12)
    if t not in ('charlm', 'fsdd_speaker'): log_ticks(ax)
    if t == 'fsdd_speaker': ax.set_ylim(-0.0006, 0.0046); ax.yaxis.set_major_locator(FixedLocator([0, 0.002, 0.004])); ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}'))
    ax.set_xticks(range(5)); ax.set_xticklabels([AN[a] for a in ACT], rotation=90); ax.set_xlim(-0.6, 4.6)
    ax.set_title(TN[t].split('\n')[0] + '\n' + YN[t] + (', linear' if t == 'fsdd_speaker' else ''), fontsize=8)
axes[1, 0].set_ylabel('Error (lower = better)')
hb = [plt.Line2D([], [], ls='', marker='o', ms=4, color='#4D4D4D', label='cause-side objective'), plt.Line2D([], [], ls='', marker='o', ms=4, mfc='white', color='#4D4D4D', label='traditional objective'),
      plt.Line2D([], [], color='black', lw=1.3, label='median of 5 seeds')]
fig.legend(handles=hb, loc='upper left', bbox_to_anchor=(X0 - 0.01, 0.415), ncol=3, fontsize=8)
fig.text(X0, 0.995, 'AGRNU beats GELU at every size on text and physics; GELU leads on the cross-modal task\nup to 50K; speech and vision stay mostly within seed spread (cause-side objective, 5 seeds)', ha='left', va='top')
fig.text(X0, 0.465, "At 50K learned AGRNU leads on text under both objectives; elsewhere the activations' means\nlie within 0.01 of each other, except GELU, which fails on the cross-modal task (traditional)", ha='left', va='top')
letter(fig, 0.0, 0.995, 'a'); letter(fig, 0.0, 0.465, 'b')
fig.savefig(FIG / 'grid_performance.png'); plt.close(fig)
print('tables in', OUT, '| figures in', FIG)
