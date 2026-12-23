"""cross_arch_analysis.py: the analysis plan of the cross-architecture runs (results/PREREGISTRATION.md), tests 1-6, the
exploratory movement thresholds, performance, and the two figures. 21 Dec 2026.

Reads the 105 new runs (agrnu_cross_arch) and the grid's 45 SeqNet runs at 50K with learned AGRNU (agrnu_morph); only reads.
Writes the tables (cross_arch_*.csv) and figures/cross_arch_census.png, figures/cross_arch_checkpoints.png to --out.

  python cross_arch_analysis.py                       (archive: the folder this script sits in, two levels up)
  python cross_arch_analysis.py --archive E:\\AGRNUARCHIVE --out somewhere --perms 200
Needs numpy, pandas, scipy, scikit-learn, matplotlib. About 8 minutes with 200 shuffles per test.
"""
import argparse, itertools, json, os, warnings
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
warnings.filterwarnings('ignore', category=FutureWarning)

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument('--archive', default=str(HERE.parent.parent), help='the folder with agrnu_cross_arch and agrnu_morph')
ap.add_argument('--out', default=str(HERE), help='where the tables and figures go (default: this script\'s folder)')
ap.add_argument('--perms', type=int, default=200, help='label shuffles per test (the plan: 200)')
args = ap.parse_args()
XA, GR, OUT = Path(args.archive) / 'agrnu_cross_arch', Path(args.archive) / 'agrnu_morph', Path(args.out)
(OUT / 'figures').mkdir(parents=True, exist_ok=True)
NPERM = args.perms

DS = ['charlm', 'fsdd_digit', 'lorenz', 'mnist_rows', 'fourwave']; ARCH = ['seqnet', 'tf', 'tcn']; LOSSES = ['cause', 'trad']
MAIN = dict(seqnet=('post-layer L1', 'post-layer L2'), tf=('MLP L1', 'MLP L2'), tcn=tuple(f'conv1d L{i}' for i in range(1, 7)))
SH = ['unchanged', 'V-rectifier', 'rising', 'falling', 'bump', 'wiggle']
PRIMARY = dict(charlm='val_bpc_clean', fsdd_digit='test_acc_clean', lorenz='next_r2_clean', mnist_rows='test_acc_clean', fourwave='future_n05')
RETRO = dict(charlm='retro_acc_clean', fsdd_digit='retro_r2_clean', lorenz='retro_r2_clean', mnist_rows='retro_r2_clean')


def retro(ds, ev):   # fourwave: worst past-wave read-out over the trained states t = 50-59, noise 0.05 (amended plan)
    return min(ev['curves_t40_59']['n05']['type_readout'][10:]) if ds == 'fourwave' else ev[RETRO[ds]]


# ---------------------------------------------------------------- load
runs, cens = [], []
def load(root, path, source):
    d = root / 'runs' / path.replace('\\', '/')
    cfg = json.load(open(d / 'config.json')); ev = json.load(open(d / 'eval.json')); cen = pd.read_csv(d / 'census.csv')
    arch, ds = cfg.get('arch', 'seqnet'), cfg.get('dataset', cfg['task'])
    meta = dict(source=source, run_id=cfg['run_id'], dataset=ds, arch=arch, loss=cfg['loss'], seed=int(cfg['seed']))
    runs.append(dict(**meta, lr=cfg['lr_net'], width=cfg['width'], n_params=ev.get('n_params'), main=ev[PRIMARY[ds]], retro=retro(ds, ev),
                     diverged=ev.get('diverged_at_step'), minutes=ev['train_seconds'] / 60))
    cens.append(cen.assign(**meta, ckpt=(100 * cen.step / cfg['steps']).round().astype(int)))
man = pd.read_csv(XA / 'manifest.csv')
for _, r in man.iterrows(): load(XA, r.path, 'new')
gm = pd.read_csv(GR / 'manifest.csv')
for _, r in gm[gm.task.isin(DS) & (gm.act == 'agrnu') & (gm['size'] == 50000) & (gm.status == 'done')].iterrows(): load(GR, r.path, 'grid')
R = pd.DataFrame(runs); A = pd.concat(cens, ignore_index=True)
A = A[[g in MAIN[a] for g, a in zip(A.group, A.arch)]].copy()           # the compared units only
print(len(R), 'runs;', R.groupby(['dataset', 'arch', 'loss']).size().agg(['min', 'max']).to_dict(), 'seeds per cell; diverged', R.diverged.notna().sum())


def shares(thr=0.1):
    lab = np.where(A.moved <= thr, 'unchanged', A.shape_any) if thr != 0.1 else A['shape'].values
    V = (A.assign(lab=lab).groupby(['dataset', 'arch', 'loss', 'seed', 'run_id', 'ckpt'])['lab'].value_counts(normalize=True)
         .unstack(fill_value=0.0).reindex(columns=SH, fill_value=0.0).reset_index())
    V['n_units'] = A.groupby(['dataset', 'arch', 'loss', 'seed', 'run_id', 'ckpt']).size().values
    return V
V = {t: shares(t) for t in (0.05, 0.1, 0.2)}

MODELS = {'logistic': lambda: make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000)),
          '1-NN': lambda: KNeighborsClassifier(n_neighbors=1, metric='manhattan')}
tv = lambda a, b: 0.5 * np.abs(np.asarray(a) - np.asarray(b)).sum()


# ---------------------------------------------------------------- test 1: reproducibility
def noise_tv(p, n, draws=500, r=np.random.default_rng(1)):
    p = np.asarray(p, float); p = p / p.sum(); a, b = r.multinomial(n, p, size=draws) / n, r.multinomial(n, p, size=draws) / n
    return float(np.median(0.5 * np.abs(a - b).sum(1)))
def t1(Vt, ck=100):
    rows = []
    for (ds, a, lo), g in Vt[Vt.ckpt == ck].groupby(['dataset', 'arch', 'loss']):
        X = g[SH].values; d = [tv(X[i], X[j]) for i, j in itertools.combinations(range(len(X)), 2)]
        rows.append(dict(dataset=ds, arch=a, loss=lo, ckpt=ck, seed_tv=np.median(d), noise_tv=noise_tv(X.mean(0), int(g.n_units.median()))))
    T = pd.DataFrame(rows); T['ratio'] = T.seed_tv / T.noise_tv; return T
def t1_verdict(T):
    out = {}
    for a, g in T.groupby('arch'):
        med, top = g.ratio.median(), g.ratio.max()
        out[a] = ('PASS' if med <= 1.5 and top <= 2.5 else 'PARTLY' if med <= 1.5 else 'FAIL', round(med, 2), round(top, 2))
    return out


# ---------------------------------------------------------------- test 2: task or architecture?
def t2(Vt, lo, ck=100, n=2000, centre=False):
    F = Vt[(Vt.ckpt == ck) & (Vt.loss == lo)]
    if centre: F = F.assign(**{s: F[s] - F.groupby('arch')[s].transform('mean') for s in SH})
    M = F.groupby(['arch', 'dataset'])[SH].mean(); cells = list(M.index); X = M.values
    D = np.array([[tv(x, y) for y in X] for x in X])
    def S(dlab):
        same_ds = [D[i, j] for i, j in itertools.combinations(range(len(cells)), 2) if dlab[i] == dlab[j] and cells[i][0] != cells[j][0]]
        same_ar = [D[i, j] for i, j in itertools.combinations(range(len(cells)), 2) if dlab[i] != dlab[j] and cells[i][0] == cells[j][0]]
        return np.median(same_ds) - np.median(same_ar), np.median(same_ds), np.median(same_ar)
    lab = [c[1] for c in cells]; s, m1, m2 = S(lab)
    r = np.random.default_rng(2); hits = 0
    for _ in range(n):
        pl = list(lab)
        for a in ARCH:
            ix = [i for i, c in enumerate(cells) if c[0] == a]; perm = r.permutation([lab[i] for i in ix])
            for i, v in zip(ix, perm): pl[i] = v
        hits += S(pl)[0] <= s
    return dict(loss=lo, centred=centre, S=s, same_dataset_other_arch=m1, same_arch_other_dataset=m2, p_task=(1 + hits) / (1 + n))


# ---------------------------------------------------------------- test 3: fossil-record test
def loao(F, target, model, centre=False, shuffle=None):
    F = F.copy()
    if centre: F[SH] = F[SH] - F.groupby('arch')[SH].transform('mean')
    y = F[target].values.copy()
    if shuffle is not None:
        for a in ARCH: ix = np.where(F.arch.values == a)[0]; y[ix] = shuffle.permutation(y[ix])
    out = {}
    for a in ARCH:
        te = F.arch.values == a; m = MODELS[model]().fit(F[SH].values[~te], y[~te]); out[a] = (y[te], m.predict(F[SH].values[te]))
    return out
def t3(Vt, ck=100, centre=False, perms=NPERM):
    F = Vt[Vt.ckpt == ck]; rows = []
    for model in MODELS:
        obs = {a: balanced_accuracy_score(*yp) for a, yp in loao(F, 'dataset', model, centre).items()}
        null = {a: [] for a in ARCH}
        if perms:
            r = np.random.default_rng(3)
            for _ in range(perms):
                for a, yp in loao(F, 'dataset', model, centre, shuffle=r).items(): null[a].append(balanced_accuracy_score(*yp))
        for a in ARCH:
            rows.append(dict(held_out=a, model=model, centred=centre, ckpt=ck, bal_acc=obs[a],
                             p=(1 + sum(x >= obs[a] for x in null[a])) / (1 + perms) if perms else np.nan))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- test 4: the objective's mark
def t4a(Vt, ck=100, perms=NPERM):
    rows = []
    for a in ARCH:
        F = Vt[(Vt.ckpt == ck) & (Vt.arch == a)]
        for model in MODELS:
            def run(yfun):
                ys, ps = [], []
                for ds, g in F.groupby('dataset'):
                    y = yfun(g); X, sd = g[SH].values, g.seed.values; p = np.empty(len(y), dtype=object)
                    for s in np.unique(sd): te = sd == s; p[te] = MODELS[model]().fit(X[~te], y[~te]).predict(X[te])
                    ys.append(y); ps.append(p)
                return balanced_accuracy_score(np.concatenate(ys), np.concatenate(ps))
            obs = run(lambda g: g.loss.values); r = np.random.default_rng(4)
            null = [run(lambda g: r.permutation(g.loss.values)) for _ in range(perms)] if perms else []
            rows.append(dict(arch=a, model=model, ckpt=ck, bal_acc=obs, p=(1 + sum(x >= obs for x in null)) / (1 + perms) if perms else np.nan))
    return pd.DataFrame(rows)
def t4b(Vt, ck=100, perms=NPERM):
    F = Vt[Vt.ckpt == ck]; rows = []
    for model in MODELS:
        def run(r=None):
            yt, yp = {a: [] for a in ARCH}, {a: [] for a in ARCH}
            for ds, g in F.groupby('dataset'):
                y = g.loss.values.copy()
                if r is not None:
                    for a in ARCH: ix = np.where(g.arch.values == a)[0]; y[ix] = r.permutation(y[ix])
                for a in ARCH:
                    te = g.arch.values == a; yt[a].append(y[te]); yp[a].append(MODELS[model]().fit(g[SH].values[~te], y[~te]).predict(g[SH].values[te]))
            return {a: balanced_accuracy_score(np.concatenate(yt[a]), np.concatenate(yp[a])) for a in ARCH}
        obs = run(); r = np.random.default_rng(5); null = [run(r) for _ in range(perms)]
        for a in ARCH: rows.append(dict(held_out=a, model=model, ckpt=ck, bal_acc=obs[a], p=(1 + sum(x[a] >= obs[a] for x in null)) / (1 + perms)))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- test 6 (amendment): the loss mark against SeqNet's
LAB = SH[1:]
def diff(g):
    m = g.groupby(['dataset', 'loss'])[LAB].mean(); return (m.xs('cause', level='loss') - m.xs('trad', level='loss')).reindex(DS)


# ---------------------------------------------------------------- run everything
F = V[0.1][V[0.1].ckpt == 100]; ref = diff(F[F.arch == 'seqnet'])
T1 = t1(V[0.1]); print('test 1:', t1_verdict(T1))
T1ck = pd.concat([t1(V[0.1], ck) for ck in (10, 25, 50, 75, 100)], ignore_index=True)
T2 = pd.DataFrame([t2(V[0.1], lo, centre=c) for c in (False, True) for lo in LOSSES]); print(T2.round(4).to_string(index=False))
T3 = pd.concat([t3(V[0.1]), t3(V[0.1], centre=True)], ignore_index=True)
T4a, T4b = t4a(V[0.1]), t4b(V[0.1])
T6 = []
for a in ['tf', 'tcn']:
    for seeds, name in (([1, 2, 3, 4], 'seeds 1-4 (the test)'), ([0], 'seed 0 (seen before)'), ([0, 1, 2, 3, 4], 'all 5 seeds')):
        d = diff(F[(F.arch == a) & F.seed.isin(seeds)]); x = ref.values.ravel(); r_obs = np.corrcoef(x, d.values.ravel())[0, 1]
        rp = [np.corrcoef(x, d.values[list(p)].ravel())[0, 1] for p in itertools.permutations(range(5))]
        T6.append(dict(arch=a, seeds=name, r=r_obs, p_exact=np.mean([v >= r_obs - 1e-12 for v in rp])))
T6 = pd.DataFrame(T6)
T5 = pd.concat([t3(V[0.1], ck=ck, perms=NPERM if ck else 0) for ck in (0, 10, 25, 50, 75)] + [T3[~T3.centred]], ignore_index=True)
T5a = pd.concat([t4a(V[0.1], ck=ck, perms=NPERM if ck else 0) for ck in (0, 10, 25, 50, 75)] + [T4a], ignore_index=True)
rows = []
for thr in (0.05, 0.1, 0.2):
    Vt = V[thr]; v1 = t1_verdict(t1(Vt))
    t3r = T3[~T3.centred] if thr == 0.1 else t3(Vt); t4r = T4a if thr == 0.1 else t4a(Vt)
    Ft = Vt[Vt.ckpt == 100]; ref_t = diff(Ft[Ft.arch == 'seqnet'])
    for a in ARCH:
        L3, L4 = t3r[(t3r.held_out == a) & (t3r.model == 'logistic')].iloc[0], t4r[(t4r.arch == a) & (t4r.model == 'logistic')].iloc[0]
        r6 = np.corrcoef(ref_t.values.ravel(), diff(Ft[(Ft.arch == a) & Ft.seed.isin([1, 2, 3, 4])]).values.ravel())[0, 1] if a != 'seqnet' else np.nan
        rows.append(dict(threshold=thr, arch=a, unchanged=Ft[Ft.arch == a].unchanged.mean(), T1=f'{v1[a][0]} ({v1[a][1]})',
                         T3_bal_acc=L3.bal_acc, T3_p=L3.p, T4a_bal_acc=L4.bal_acc, T4a_p=L4.p, T6_r=r6))
TH = pd.DataFrame(rows)
P = []
for (ds, a), g in R.groupby(['dataset', 'arch']):
    c, t = g[g.loss == 'cause'], g[g.loss == 'trad']
    for m in ('main', 'retro'):
        P.append(dict(dataset=ds, arch=a, score=m, cause=c[m].mean(), cause_sd=c[m].std(), trad=t[m].mean(), trad_sd=t[m].std(),
                      p_welch=stats.ttest_ind(c[m], t[m], equal_var=False).pvalue))
P = pd.DataFrame(P)
CF = {a: pd.DataFrame(confusion_matrix(yt, yp, labels=DS), index=DS, columns=DS) for a, (yt, yp) in loao(F, 'dataset', 'logistic').items()}
Sm = F.groupby(['dataset', 'arch', 'loss'])[SH].mean()
tabs = {
 'test1_reproducibility.csv': T1ck, 'test2_task_vs_architecture.csv': T2,
 'test3_5_dataset_decoding.csv': pd.concat([T5.assign(centred=False), T3[T3.centred]], ignore_index=True),
 'test4a_5_loss_within_architecture.csv': T5a, 'test4b_loss_across_architectures.csv': T4b, 'test6_loss_mark_vs_seqnet.csv': T6,
 'exploratory_thresholds.csv': TH, 'performance_cause_vs_trad.csv': P, 'census_final_mean_of_seeds.csv': Sm.reset_index(),
 'census_unchanged_by_checkpoint.csv': V[0.1].groupby(['arch', 'dataset', 'ckpt']).unchanged.mean().unstack('ckpt').reset_index(),
 'test3_confusions_logistic.csv': pd.concat({a: c for a, c in CF.items()}, names=['held_out', 'true']).reset_index()}
for n, t in tabs.items(): t.to_csv(OUT / f'cross_arch_{n}', index=False)
print('tables written to', OUT)


# ---------------------------------------------------------------- figures (plain matplotlib)
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
plt.rcParams.update({'font.size': 9, 'axes.titlesize': 9, 'axes.labelsize': 9, 'legend.fontsize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
                     'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False, 'savefig.dpi': 400, 'savefig.bbox': 'tight',
                     'axes.titleweight': 'regular', 'xtick.direction': 'out', 'ytick.direction': 'out'})
def letter(ax, l, dx, dy): ax.text(dx, dy, l, transform=ax.transAxes, fontsize=10, fontweight='bold', va='bottom', ha='left')
ARCHN = dict(seqnet='SeqNet', tf='Transformer', tcn='1D CNN'); DSN = dict(charlm='Text', fsdd_digit='Speech', lorenz='Physics', mnist_rows='Vision', fourwave='Cross-modal')
COL = {'unchanged': '#DDDDDD', 'V-rectifier': '#0072B2', 'rising': '#E69F00', 'falling': '#009E73', 'bump': '#CC79A7', 'wiggle': '#56B4E9'}
AC = dict(seqnet='#333333', tcn='#D55E00', tf='#5E3C99'); AM = dict(seqnet='o', tcn='s', tf='^')

# Figure 1: final census (mean of 5 seeds) per dataset, architecture and loss; the loss mark against SeqNet's (test 6, seeds 1-4)
pts = {a: (ref.values.ravel(), diff(F[(F.arch == a) & F.seed.isin([1, 2, 3, 4])]).values.ravel()) for a in ['tcn', 'tf']}
T6s = T6[T6.seeds.str.startswith('seeds 1-4')].set_index('arch')
fig = plt.figure(figsize=(7.2, 5.8))
ax = fig.add_axes([0.20, 0.07, 0.40, 0.76]); bx = fig.add_axes([0.73, 0.34, 0.25, 0.38])
ypos, ticks, tl, y = {}, [], [], 0.0
for ds in DS:
    ax.text(-0.02, y, DSN[ds], transform=ax.get_yaxis_transform(), ha='right', va='center', fontweight='bold'); y += 1.0
    for a in ARCH:
        for lo in LOSSES:
            ypos[(ds, a, lo)] = y; ticks.append(y); tl.append(f'{ARCHN[a]}, {"cause" if lo == "cause" else "trad."}'); y += 1.0
    y += 0.5
for (ds, a, lo), yy in ypos.items():
    left = 0.0
    for s in SH:
        v = float(Sm.loc[(ds, a, lo), s]); ax.barh(yy, v, left=left, height=0.8, color=COL[s], edgecolor='white', linewidth=0.3); left += v
ax.set_yticks(ticks); ax.set_yticklabels(tl); ax.set_xlim(0, 1); ax.set_ylim(y - 0.6, -0.6)
ax.set_xlabel('Share of compared units (mean of 5 seeds)'); ax.tick_params(axis='y', length=0)
ax.set_title('The architecture sets how many units count as moved', loc='left', pad=36)
ax.legend([plt.Rectangle((0, 0), 1, 1, color=COL[s]) for s in SH], SH, ncol=3, loc='lower left', bbox_to_anchor=(-0.02, 1.01),
          handlelength=1.0, columnspacing=0.8, borderaxespad=0)
letter(ax, 'a', -0.42, 1.13)
lim = 0.45
bx.axhline(0, color='#BBBBBB', lw=0.6, zorder=0); bx.axvline(0, color='#BBBBBB', lw=0.6, zorder=0)
bx.plot([-lim, lim], [-lim, lim], ls='--', color='#888888', lw=0.8, zorder=0)
bx.scatter(*pts['tcn'], s=16, color=AC['tcn'], marker='s', label=f'1D CNN (r = {T6s.r["tcn"]:.2f})', zorder=3)
bx.scatter(*pts['tf'], s=20, facecolor='white', edgecolor=AC['tf'], marker='^', label=f'Transformer (r = {T6s.r["tf"]:.2f})', zorder=2)
bx.set_xlim(-lim, lim); bx.set_ylim(-lim, lim); bx.set_aspect('equal')
bx.set_xlabel('SeqNet: cause minus trad. share'); bx.set_ylabel('New network: same (seeds 1-4)')
bx.set_title('The objective marks the CNN\nas it marks SeqNet', loc='left')
bx.legend(loc='upper left', bbox_to_anchor=(-0.05, -0.30), handletextpad=0.3, borderaxespad=0)
letter(bx, 'b', -0.30, 1.25)
fig.savefig(OUT / 'figures' / 'cross_arch_census.png'); plt.close(fig)

# Figure 2: decoding at every checkpoint (tests 3, 4a, 5) and units unchanged through training
CK = [0, 10, 25, 50, 75, 100]
a3 = T5[T5.model == 'logistic']; a4 = T5a[T5a.model == 'logistic']
un = V[0.1].groupby(['arch', 'dataset', 'ckpt']).unchanged.mean().unstack('ckpt')
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.7), gridspec_kw=dict(wspace=0.42))
for ax, D, key, chance, ttl, yl in ((axs[0], a3, 'held_out', 0.2, 'An unseen network\'s task:\nabove chance, but coarse', 'Balanced accuracy, task'),
                                    (axs[1], a4, 'arch', 0.5, 'The objective is readable\nfrom 10 % of training', 'Balanced accuracy, objective')):
    ax.axhline(chance, ls='--', color='#888888', lw=0.8, zorder=0)
    ax.text(100, chance, 'chance', ha='right', va='bottom', color='#6B6B6B', fontsize=7)
    for a in ARCH:
        g = D[D[key] == a].sort_values('ckpt'); ax.plot(g.ckpt, g.bal_acc, color=AC[a], lw=1.3, zorder=2)
        g = g[g.ckpt > 0]; sig = g.p.lt(0.05).values
        ax.scatter(g.ckpt[sig], g.bal_acc[sig], color=AC[a], marker=AM[a], s=22, zorder=3)
        ax.scatter(g.ckpt[~sig], g.bal_acc[~sig], facecolor='white', edgecolor=AC[a], marker=AM[a], s=22, zorder=3)
    ax.set_xticks([0, 25, 50, 75, 100]); ax.set_xlim(-4, 104); ax.set_xlabel('% of training'); ax.set_ylabel(yl); ax.set_title(ttl, loc='left')
axs[0].set_ylim(0, 1.0); axs[1].set_ylim(0.4, 1.02)
axs[0].legend([Line2D([], [], color=AC[a], marker=AM[a], lw=1.3, ms=4) for a in ARCH] + [Line2D([], [], ls='', marker='o', mfc='white', mec='#6B6B6B', ms=4)],
              [f'held out: {ARCHN[a]}' for a in ARCH] + ['open: p ≥ 0.05'], loc='upper left', handlelength=1.6, borderaxespad=0.1, labelspacing=0.3)
ax = axs[2]
for a in ARCH:
    m, lo, hi = un.loc[a].mean(axis=0), un.loc[a].min(axis=0), un.loc[a].max(axis=0)
    ax.fill_between(CK, lo[CK], hi[CK], color=AC[a], alpha=0.15, lw=0); ax.plot(CK, m[CK], color=AC[a], marker=AM[a], ms=3.5, lw=1.3)
    ax.text(103, m[100], ARCHN[a], color=AC[a], va='center', ha='left', fontsize=8)
ax.set_xticks([0, 25, 50, 75, 100]); ax.set_xlim(-4, 104); ax.set_ylim(0, 1.02); ax.set_xlabel('% of training'); ax.set_ylabel('Share of units unchanged')
ax.set_title('Units settle in the first\nhalf of training', loc='left')
for ax, l in zip(axs, 'abc'): letter(ax, l, -0.30, 1.20)
fig.savefig(OUT / 'figures' / 'cross_arch_checkpoints.png'); plt.close(fig)
print('figures written to', OUT / 'figures')
