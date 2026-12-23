"""lr_confound_analysis.py: tests L1-L4 of agrnu_lr_confound/results/PREREGISTRATION_LR.md, the exploratory checks and the
figure (21 Dec 2026).

The design: text (charlm) and physics (lorenz), SeqNet, transformer and 1D CNN, 2 losses, 5 seeds, at learning rate 0.003
(the 60 runs of confound_bulletproofing.py) and 0.01 (the runs they were copied from, in the grid and the cross-architecture
folders). Only reads them.

  python lr_confound_analysis.py [--archive E:\\AGRNUARCHIVE] [--out ...] [--perms 200]
Writes lr_*.csv and figures/lr_confound.png to --out (default agrnu_lr_confound\\results). About 3 minutes.
Needs numpy, pandas, scipy, scikit-learn, matplotlib.
"""
import argparse, glob, itertools, json, os, warnings
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import balanced_accuracy_score
warnings.filterwarnings('ignore')

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument('--archive', default=str(HERE)); ap.add_argument('--out', default=None); ap.add_argument('--perms', type=int, default=200)
args = ap.parse_args()
B = Path(args.archive); LR, XA, GR = B / 'agrnu_lr_confound', B / 'agrnu_cross_arch', B / 'agrnu_morph'
OUT = Path(args.out) if args.out else LR / 'results'; (OUT / 'figures').mkdir(parents=True, exist_ok=True)
NPERM = args.perms
NETS = ['seqnet', 'tf', 'tcn']; DS2 = ['charlm', 'lorenz']; LOSSES = ['cause', 'trad']
MAIN = dict(seqnet=('post-layer L1', 'post-layer L2'), tf=('MLP L1', 'MLP L2'), tcn=tuple(f'conv1d L{i}' for i in range(1, 7)))
SH = ['unchanged', 'V-rectifier', 'rising', 'falling', 'bump', 'wiggle']; LAB = SH[1:]; MOV = [f'moved {s}' for s in LAB]
SHOWN = dict(charlm='val_bpc_clean', lorenz='next_r2_clean'); RETRO = dict(charlm='retro_acc_clean', lorenz='retro_r2_clean')

# ---------------------------------------------------------------- load the 120 runs
rows, cen_rows = [], []
def load(d, source):
    cfg = json.load(open(f'{d}/config.json')); ev = json.load(open(f'{d}/eval.json')); arch = cfg.get('arch', 'seqnet'); ds = cfg.get('dataset', cfg['task'])
    cen = pd.read_csv(f'{d}/census.csv'); cen = cen[cen.group.isin(MAIN[arch])].copy(); cen['ckpt'] = (100 * cen.step / cfg['steps']).round().astype(int)
    meta = dict(source=source, run_id=cfg['run_id'], dataset=ds, arch=arch, loss=cfg['loss'], seed=int(cfg['seed']), lr=round(cfg['lr_net'], 6))
    rows.append(dict(**meta, main=ev[SHOWN[ds]], retro=ev[RETRO[ds]], diverged=ev.get('diverged_at_step'), minutes=ev['train_seconds'] / 60))
    for ck, g in cen.groupby('ckpt'):
        cen_rows.append(dict(**meta, ckpt=ck, n_units=len(g), **g['shape'].value_counts(normalize=True).reindex(SH, fill_value=0.0).to_dict()))
for dn in glob.glob(f'{LR}/runs/**/DONE', recursive=True): load(os.path.dirname(dn), 'lr_confound')
for ds in DS2:
    for d in glob.glob(f'{GR}/runs/{ds}/agrnu/50000/*/seed*'):
        if os.path.exists(f'{d}/DONE'): load(d, 'grid')
    for a in ('tf', 'tcn'):
        for d in glob.glob(f'{XA}/runs/{ds}__{a}/agrnu/50000/*/seed*'):
            if os.path.exists(f'{d}/DONE'): load(d, 'cross_arch')
R = pd.DataFrame(rows); V = pd.DataFrame(cen_rows)
print(len(R), 'runs;', R.groupby(['arch', 'dataset', 'loss', 'lr']).size().agg(['min', 'max']).to_dict(), 'seeds per cell; diverged', R.diverged.notna().sum())
V['lrlab'] = V.lr.map({0.01: 'lr 0.01', 0.003: 'lr 0.003'})
V[MOV] = V[LAB].values / np.clip(1 - V['unchanged'].values[:, None], 1e-9, None)
F = V[V.ckpt == 100].copy()
MODELS = {'logistic': lambda: make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000)),
          '1-NN': lambda: KNeighborsClassifier(n_neighbors=1, metric='manhattan')}
tv = lambda a, b: 0.5 * np.abs(np.asarray(a) - np.asarray(b)).sum()
pval = lambda obs, null: (1 + sum(x >= obs for x in null)) / (1 + len(null))

# ---------------------------------------------------------------- L1: the learning rate's mark
def l1(D, model, feats=SH, r=None):
    ys, ps = [], []
    for ds, g in D.groupby('dataset'):
        y = g.lrlab.values.copy()
        if r is not None: y = r.permutation(y)
        X, sd = g[feats].values, g.seed.values; p = np.empty(len(y), dtype=object)
        for s in np.unique(sd): te = sd == s; p[te] = MODELS[model]().fit(X[~te], y[~te]).predict(X[te])
        ys.append(y); ps.append(p)
    return balanced_accuracy_score(np.concatenate(ys), np.concatenate(ps))
def L1(Fx):
    out = []
    for a in NETS:
        D = Fx[Fx.arch == a]
        for model in MODELS:
            obs = l1(D, model); r = np.random.default_rng(6); out.append(dict(network=a, model=model, ckpt=int(Fx.ckpt.iloc[0]), bal_acc=obs, p=pval(obs, [l1(D, model, r=r) for _ in range(NPERM)])))
    return pd.DataFrame(out)
T1 = L1(F)

# ---------------------------------------------------------------- L2: how far each factor moves the census
L2 = []
for a in NETS:
    Mn = F[F.arch == a].groupby(['dataset', 'loss', 'lr'])[SH].mean()
    d_lr = [tv(Mn.loc[(ds, lo, 0.01)], Mn.loc[(ds, lo, 0.003)]) for ds in DS2 for lo in LOSSES]
    d_ds = [tv(Mn.loc[('charlm', lo, lr)], Mn.loc[('lorenz', lo, lr)]) for lo in LOSSES for lr in (0.01, 0.003)]
    d_lo = [tv(Mn.loc[(ds, 'cause', lr)], Mn.loc[(ds, 'trad', lr)]) for ds in DS2 for lr in (0.01, 0.003)]
    d_sd = [np.median([tv(x, y) for x, y in itertools.combinations(g[SH].values, 2)]) for _, g in F[F.arch == a].groupby(['dataset', 'loss', 'lr'])]
    L2.append(dict(network=a, learning_rate=np.median(d_lr), dataset=np.median(d_ds), loss=np.median(d_lo), seeds=np.median(d_sd),
                   ratio_lr_to_dataset=np.median(d_lr) / np.median(d_ds), lr_pairs=np.round(d_lr, 3).tolist(), dataset_pairs=np.round(d_ds, 3).tolist(), loss_pairs=np.round(d_lo, 3).tolist()))
L2 = pd.DataFrame(L2)

# ---------------------------------------------------------------- L3: the task record, learning rate fixed (a) and crossed (b)
def l3(Dtr, Dte, model, feats=SH, r=None):
    out = {}
    for a in NETS:
        tr, te = Dtr[Dtr.arch != a], Dte[Dte.arch == a]; y = tr.dataset.values.copy()
        if r is not None:
            for b in NETS:
                ix = np.where(tr.arch.values == b)[0]; y[ix] = r.permutation(y[ix])
        out[a] = balanced_accuracy_score(te.dataset.values, MODELS[model]().fit(tr[feats].values, y).predict(te[feats].values))
    return out
def L3(Fx, feats=SH, models=MODELS):
    rows = []
    for tr_lr, te_lr in ((0.01, 0.01), (0.003, 0.003), (0.01, 0.003), (0.003, 0.01)):
        Dtr, Dte = Fx[Fx.lr == tr_lr], Fx[Fx.lr == te_lr]
        for model in models:
            obs = l3(Dtr, Dte, model, feats); r = np.random.default_rng(8); null = [l3(Dtr, Dte, model, feats, r) for _ in range(NPERM)]
            for a in NETS: rows.append(dict(train_lr=tr_lr, test_lr=te_lr, held_out=a, model=model, bal_acc=obs[a], p=pval(obs[a], [n[a] for n in null])))
    return pd.DataFrame(rows)
T3 = L3(F); T3m = L3(F, MOV)
Fc = F.copy(); Fc[SH] = Fc[SH] - Fc.groupby(['arch', 'lr'])[SH].transform('mean')        # exploratory: centred on each network's mean
L3c = L3(Fc, SH, {'logistic': MODELS['logistic']}).drop(columns='model')

# ---------------------------------------------------------------- L4: the loss's mark across learning rates
def l4(D, model, tr, te, r=None):
    ys, ps = [], []
    for ds, g in D.groupby('dataset'):
        a_, b_ = g[g.lr == tr], g[g.lr == te]; y = a_.loss.values.copy()
        if r is not None: y = r.permutation(y)
        ys.append(b_.loss.values); ps.append(MODELS[model]().fit(a_[SH].values, y).predict(b_[SH].values))
    return balanced_accuracy_score(np.concatenate(ys), np.concatenate(ps))
T4 = []
for a in NETS:
    D = F[F.arch == a]
    for tr, te in ((0.01, 0.003), (0.003, 0.01)):
        for model in MODELS:
            obs = l4(D, model, tr, te); r = np.random.default_rng(7); T4.append(dict(network=a, train_lr=tr, test_lr=te, model=model, bal_acc=obs, p=pval(obs, [l4(D, model, tr, te, r) for _ in range(NPERM)])))
T4 = pd.DataFrame(T4)

# ---------------------------------------------------------------- exploratory
rows = []
for a in NETS:                                                   # the dataset within one network, across a change of learning rate
    for tr, te in ((0.01, 0.003), (0.003, 0.01)):
        A_, B_ = F[(F.arch == a) & (F.lr == tr)], F[(F.arch == a) & (F.lr == te)]
        def run(r=None):
            y = A_.dataset.values.copy()
            if r is not None: y = r.permutation(y)
            return balanced_accuracy_score(B_.dataset.values, MODELS['logistic']().fit(A_[SH].values, y).predict(B_[SH].values))
        obs = run(); r = np.random.default_rng(9); rows.append(dict(network=a, train_lr=tr, test_lr=te, dataset_bal_acc=obs, p=pval(obs, [run(r) for _ in range(NPERM)])))
WD = pd.DataFrame(rows)
L1ck = pd.concat([L1(V[V.ckpt == ck].copy()) for ck in (10, 25, 50, 75)] + [T1], ignore_index=True)
Mall = F.groupby(['arch', 'dataset', 'loss', 'lr'])[SH].mean()
Pw = []
for (a, ds, lo), g in R.groupby(['arch', 'dataset', 'loss']):
    Pw.append(dict(network=a, dataset=ds, loss=lo, main_001=g[g.lr == 0.01].main.mean(), main_0003=g[g.lr == 0.003].main.mean(),
                   p_main=stats.ttest_ind(g[g.lr == 0.01].main, g[g.lr == 0.003].main, equal_var=False).pvalue,
                   retro_001=g[g.lr == 0.01].retro.mean(), retro_0003=g[g.lr == 0.003].retro.mean()))
Pw = pd.DataFrame(Pw)

L2o = L2.copy()
for k in ('lr_pairs', 'dataset_pairs', 'loss_pairs'): L2o[k] = L2o[k].map(lambda v: ' '.join(f'{x:.3f}' for x in v))
tabs = {'L1_learning_rate_mark.csv': L1ck, 'L2_distances.csv': L2o, 'L3_dataset_unseen_network.csv': T3, 'L3_moved_mix_only.csv': T3m,
        'L3_centred_exploratory.csv': L3c, 'L4_loss_across_learning_rates.csv': T4, 'dataset_within_network_across_lr.csv': WD,
        'census_mean_of_seeds.csv': Mall.reset_index(), 'performance.csv': Pw}
for n, t in tabs.items(): t.to_csv(OUT / f'lr_{n}', index=False)
lg1, lg3, lg4 = T1[T1.model == 'logistic'], T3[T3.model == 'logistic'], T4[T4.model == 'logistic']
print('L1:', {a: 'LEAVES A MARK' if lg1[lg1.network == a].p.iloc[0] < 0.05 else 'NO MARK' for a in NETS})
print('L2:', 'SMALLER THAN THE DATASET\'S' if (L2.ratio_lr_to_dataset < 1).all() else 'NOT SMALLER IN EVERY NETWORK', L2.ratio_lr_to_dataset.round(2).tolist())
print('L3 (a):', 'SURVIVES' if (lg3[lg3.train_lr == lg3.test_lr].p < 0.05).all() else 'DOES NOT SURVIVE',
      '| (b):', 'SURVIVES' if all((g.p < 0.05).sum() >= 2 for _, g in lg3[lg3.train_lr != lg3.test_lr].groupby('train_lr')) else 'DOES NOT SURVIVE')
print('L4:', {a: 'PASS' if (lg4[lg4.network == a].p < 0.05).all() else 'FAIL' for a in NETS})

# ---------------------------------------------------------------- figure (plain matplotlib)
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
plt.rcParams.update({'font.size': 9, 'axes.titlesize': 9, 'axes.labelsize': 9, 'legend.fontsize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
                     'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False, 'savefig.dpi': 400, 'savefig.bbox': 'tight',
                     'xtick.direction': 'out', 'ytick.direction': 'out'})
def letter(ax, l, dx, dy): ax.text(dx, dy, l, transform=ax.transAxes, fontsize=10, fontweight='bold', va='bottom', ha='left')
NETN = dict(seqnet='SeqNet', tf='Transformer', tcn='1D CNN'); AC = dict(seqnet='#333333', tcn='#D55E00', tf='#5E3C99'); AM = dict(seqnet='o', tcn='s', tf='^')
B_rows = [('learning rate, within the network (L1)', {a: (lg1[lg1.network == a].bal_acc.mean(), bool((lg1[lg1.network == a].p < 0.05).all())) for a in NETS}),
          ('loss, after a change of learning rate (L4)', {a: (lg4[lg4.network == a].bal_acc.mean(), bool((lg4[lg4.network == a].p < 0.05).all())) for a in NETS}),
          ('dataset, after a change of learning rate (same network)', {a: (WD[WD.network == a].dataset_bal_acc.mean(), bool((WD[WD.network == a].p < 0.05).all())) for a in NETS}),
          ('dataset, in an unseen network, same rate (L3a)', {a: (lg3[(lg3.held_out == a) & (lg3.train_lr == lg3.test_lr)].bal_acc.mean(), bool((lg3[(lg3.held_out == a) & (lg3.train_lr == lg3.test_lr)].p < 0.05).all())) for a in NETS})]
fig = plt.figure(figsize=(7.0, 5.2))
ax = fig.add_axes([0.09, 0.60, 0.42, 0.31]); cx = fig.add_axes([0.64, 0.60, 0.20, 0.31]); bx = fig.add_axes([0.40, 0.08, 0.44, 0.31])
facs = [('seeds', 'seeds'), ('learning_rate', 'learning rate'), ('loss', 'loss'), ('dataset', 'dataset')]; w = 0.26
for j, a in enumerate(NETS):
    row = L2[L2.network == a].iloc[0]
    for i, (k, _) in enumerate(facs):
        x = i + (j - 1) * w; ax.bar(x, row[k], width=w * 0.9, color=AC[a], alpha=0.35, lw=0)
        if k != 'seeds':
            pts = row[{'learning_rate': 'lr_pairs', 'loss': 'loss_pairs', 'dataset': 'dataset_pairs'}[k]]
            ax.scatter([x] * len(pts), pts, s=10, color=AC[a], marker=AM[a], zorder=3, lw=0)
ax.set_xticks(range(len(facs))); ax.set_xticklabels([f[1] for f in facs]); ax.set_ylabel('Census distance\nbetween cells')
ax.set_title('The learning rate moves the census less than the dataset', loc='left'); ax.set_ylim(0, 0.7); ax.tick_params(axis='x', length=0)
ax.legend([Line2D([], [], ls='', marker=AM[a], color=AC[a], ms=5) for a in NETS], [NETN[a] for a in NETS], loc='upper left', handletextpad=0.2, borderaxespad=0.2)
for a in NETS:
    for ds in DS2:
        for lo in LOSSES:
            y0, y1 = Mall.loc[(a, ds, lo, 0.01), 'unchanged'], Mall.loc[(a, ds, lo, 0.003), 'unchanged']
            cx.plot([0, 1], [y0, y1], color=AC[a], marker=AM[a], ms=3.5, lw=1.0, ls='-' if ds == 'charlm' else ':')
cx.set_xticks([0, 1]); cx.set_xticklabels(['0.01', '0.003']); cx.set_xlim(-0.2, 1.2); cx.set_ylim(0, 1.02)
cx.set_xlabel('Network learning rate'); cx.set_ylabel('Share unchanged'); cx.set_title('A slower network\nreshapes more units', loc='left')
cx.legend([Line2D([], [], color='#6B6B6B', lw=1.0, ls='-'), Line2D([], [], color='#6B6B6B', lw=1.0, ls=':')], ['text', 'physics'], loc='upper left', bbox_to_anchor=(1.03, 1.0), handlelength=1.6, borderaxespad=0)
for i, (name, v) in enumerate(B_rows):
    for j, a in enumerate(NETS):
        x, sig = v[a]; yy = i + (j - 1) * 0.22
        bx.scatter(x, yy, s=28, marker=AM[a], color=AC[a] if sig else 'white', edgecolor=AC[a], zorder=3, lw=1.0)
bx.axvline(0.5, ls='--', color='#888888', lw=0.8, zorder=0); bx.text(0.51, -0.5, 'chance', ha='left', va='center', color='#6B6B6B', fontsize=7)
bx.set_yticks(range(len(B_rows))); bx.set_yticklabels([n for n, _ in B_rows]); bx.set_ylim(len(B_rows) - 0.5, -0.75); bx.set_xlim(0, 1.05)
bx.set_xlabel('Balanced accuracy'); bx.set_title('What can still be named', loc='left'); bx.tick_params(axis='y', length=0)
bx.legend([Line2D([], [], ls='', marker='o', mfc='#6B6B6B', mec='#6B6B6B', ms=5), Line2D([], [], ls='', marker='o', mfc='white', mec='#6B6B6B', ms=5)],
          ['p < 0.05 both ways', 'p ≥ 0.05 in one or both'], loc='upper left', bbox_to_anchor=(0.0, 0.93), handletextpad=0.2, borderaxespad=0)
letter(ax, 'a', -0.20, 1.08); letter(cx, 'b', -0.42, 1.16); letter(bx, 'c', -0.85, 1.10)
fig.savefig(OUT / 'figures' / 'lr_confound.png'); plt.close(fig)
print('written to', OUT)
