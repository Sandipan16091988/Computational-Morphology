"""Decoding test for the AGRNU morphology grid: can a run's task, size and loss be read from its shape census alone?

For every learned-AGRNU run, the share of each calibrated census label among its post-layer units (and, as a second
feature set, its attention units too). Two classifiers: logistic regression on standardised shares, and the nearest run
by L1 distance. Each test holds out whole groups of runs: one seed (task), one size (task), one task (loss); 'task given'
fits a separate classifier inside each task. Balanced accuracy against chance (1 / classes), with a p-value from 200 label
shuffles at the final checkpoint. The same tests at 0, 10, 25, 50 and 100% of training.

Default layout (script kept in agrnu_morph/results):  python census_decoding.py
Other layouts:  python census_decoding.py --archive E:/AGRNUARCHIVE/agrnu_morph --out some/folder
Writes census_decoding.csv and figures/census_decoding.png. Needs numpy, pandas, scikit-learn, matplotlib. About 2 minutes.
"""
import argparse, os, warnings
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
warnings.filterwarnings('ignore', category=UserWarning)

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument('--archive', default=str(HERE.parent), help='agrnu_morph folder (holds manifest.csv and runs/)')
ap.add_argument('--out', default=str(HERE), help='folder for the table; the figure goes to its figures/ subfolder')
ap.add_argument('--perms', type=int, default=200, help='label shuffles for the p-values')
args = ap.parse_args()
B, OUT = Path(args.archive), Path(args.out); FIG = OUT / 'figures'; FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({'font.size': 9, 'axes.titlesize': 9, 'axes.labelsize': 9, 'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 8,
                     'axes.titlelocation': 'left', 'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False,
                     'savefig.dpi': 400, 'savefig.bbox': 'tight', 'pdf.fonttype': 42})

# ---------------------------------------------------------------- census shares per run, unit type and checkpoint
man = pd.read_csv(B / 'manifest.csv'); man['path'] = man.path.str.replace('\\', '/', regex=False)
rows = []
for _, r in man[man.act == 'agrnu'].iterrows():
    d = pd.read_csv(B / 'runs' / r.path / 'census.csv')
    d['task'], d['size'], d['loss'], d['seed'] = r.task, int(r['size']), r.loss, int(r.seed)
    d['ckpt'] = (100 * d.step / int(r.steps)).round().astype(int)
    rows.append(d)
A = pd.concat(rows, ignore_index=True); A['utype'] = np.where(A.group.str.startswith('post'), 'post-layer', 'attention')
SH = ['unchanged', 'V-rectifier', 'rising', 'falling', 'bump', 'wiggle']
V = A.groupby(['task', 'size', 'loss', 'seed', 'ckpt', 'utype'])['shape'].value_counts(normalize=True).unstack(fill_value=0.0).reindex(columns=SH, fill_value=0.0)
V = V.unstack('utype'); V.columns = [f'{u}|{s}' for s, u in V.columns]; V = V.fillna(0.0).reset_index()
POST = [f'post-layer|{s}' for s in SH]; BOTH = POST + [f'attention|{s}' for s in SH]

# ---------------------------------------------------------------- decoding
MODELS = {'logistic': lambda: make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000)),
          '1-NN': lambda: KNeighborsClassifier(n_neighbors=1, metric='manhattan')}
def cv_pred(X, y, groups, mk):
    p = np.empty(len(y), dtype=object)
    for g in np.unique(groups):
        te = groups == g; m = mk().fit(X[~te], y[~te]); p[te] = m.predict(X[te])
    return p
def run_test(D, feats, target, group, within=None, mk=None):
    parts = [D] if within is None else [g for _, g in D.groupby(within)]
    ys, ps = [], []
    for g in parts:
        X, y, gr = g[feats].values, g[target].astype(str).values, g[group].values
        ps.append(cv_pred(X, y, gr, mk)); ys.append(y)
    y, p = np.concatenate(ys), np.concatenate(ps)
    return balanced_accuracy_score(y, p), y, p
def perm_p(D, feats, target, group, within, mk, obs, n, seed=0):
    r = np.random.default_rng(seed); hits = 0
    for _ in range(n):
        Dp = D.copy()
        if within is None: Dp[target] = r.permutation(Dp[target].values)
        else: Dp[target] = Dp.groupby(within)[target].transform(lambda s: r.permutation(s.values))
        hits += run_test(Dp, feats, target, group, within, mk)[0] >= obs
    return (1 + hits) / (1 + n)
def tests(ck):
    F = V[V.ckpt == ck]; cause = F[(F.loss == 'cause') & (F.task != 'fsdd_speaker')]
    lb = F[(F['size'] == 50_000) & F.task.isin(['charlm', 'fourwave', 'fsdd_digit', 'lorenz'])]
    return {'task, unseen seed': (F, 'task', 'seed', None, 6), 'task, unseen size': (cause, 'task', 'size', None, 5),
            'size, unseen seed (task known)': (cause, 'size', 'seed', 'task', 5), 'loss, unseen seed (task known)': (lb, 'loss', 'seed', 'task', 2),
            'loss, unseen seed (task not given)': (lb, 'loss', 'seed', None, 2), 'loss, unseen task': (lb, 'loss', 'task', None, 2)}
rows, CONF = [], {}
for ck in (0, 10, 25, 50, 100):
    for name, (D, tgt, grp, within, k) in tests(ck).items():
        for fs_name, fs in (('post-layer', POST), ('post-layer + attention', BOTH)):
            for mname, mk in MODELS.items():
                acc, y, p = run_test(D, fs, tgt, grp, within, mk)
                pv = perm_p(D, fs, tgt, grp, within, mk, acc, args.perms) if (ck == 100 and fs_name == 'post-layer') else np.nan
                rows.append(dict(checkpoint=ck, test=name, features=fs_name, model=mname, runs=len(D), classes=k, chance=1 / k, balanced_accuracy=acc, p_perm=pv))
                if ck == 100 and fs_name == 'post-layer' and mname == 'logistic': CONF[name] = (y, p)
DEC = pd.DataFrame(rows); DEC.to_csv(OUT / 'census_decoding.csv', index=False)
print(DEC[(DEC.checkpoint == 100) & (DEC.features == 'post-layer')].pivot(index='test', columns='model', values=['balanced_accuracy', 'p_perm']).round(3).to_string())

# ---------------------------------------------------------------- figure
TESTS = [('task, unseen seed', 'Task, unseen seed'), ('task, unseen size', 'Task, unseen size'), ('size, unseen seed (task known)', 'Size, task given'),
         ('loss, unseen seed (task known)', 'Objective, task given'), ('loss, unseen seed (task not given)', 'Objective, task not given'), ('loss, unseen task', 'Objective, unseen task')]
MC = {'logistic': '#0072B2', '1-NN': '#D55E00'}
labs = ['charlm', 'fsdd_digit', 'fsdd_speaker', 'lorenz', 'mnist_rows', 'fourwave']
short = {'charlm': 'Text', 'fsdd_digit': 'Speech digit', 'fsdd_speaker': 'Speaker', 'lorenz': 'Physics', 'mnist_rows': 'Vision', 'fourwave': 'Cross-modal'}
fin = DEC[(DEC.checkpoint == 100) & (DEC.features == 'post-layer')]
y, p = CONF['task, unseen seed']; cm = confusion_matrix(y, p, labels=labs)
errors = cm.sum() - np.trace(cm); dv = cm[1, 4] + cm[4, 1]
fig = plt.figure(figsize=(7.0, 6.1))
axA = fig.add_axes([0.20, 0.60, 0.36, 0.29]); axC = fig.add_axes([0.725, 0.60, 0.255, 0.29])
axB = [fig.add_axes([0.085 + j * 0.232, 0.07, 0.19, 0.26]) for j in range(4)]
for i, (key, lab) in enumerate(TESTS):
    r = fin[fin.test == key]; ch = r.chance.iloc[0]
    axA.plot([ch, ch], [i - 0.32, i + 0.32], color='#8C8C8C', lw=1.6, zorder=1)
    for m, mk, dy in (('logistic', 'o', -0.13), ('1-NN', 's', 0.13)):
        axA.scatter(r[r.model == m].balanced_accuracy.iloc[0], i + dy, s=30, marker=mk, color=MC[m], zorder=3,
                    label=('logistic regression' if m == 'logistic' else 'nearest run') if i == 0 else None)
axA.set_yticks(range(len(TESTS))); axA.set_yticklabels([l for _, l in TESTS]); axA.set_ylim(len(TESTS) - 0.4, -0.6)
axA.set_xlim(0, 1.0); axA.set_xlabel('Balanced accuracy on held-out runs')
axA.plot([], [], color='#8C8C8C', lw=1.6, label='chance'); axA.legend(loc='lower left', fontsize=7, handletextpad=0.3, borderaxespad=0.2)
axA.set_title("Shapes alone name a held-out run's task,\nsize and (given the task) objective; the\nobjective's mark fails on an unseen task")
axC.imshow(cm, cmap='Blues', vmin=0, vmax=30)
for a in range(6):
    for b in range(6):
        axC.text(b, a, str(cm[a, b]) if cm[a, b] else '', ha='center', va='center', fontsize=7, color='white' if cm[a, b] > 15 else 'black')
axC.set_xticks(range(6)); axC.set_xticklabels([short[t] for t in labs], rotation=60, ha='right'); axC.set_yticks(range(6)); axC.set_yticklabels([short[t] for t in labs])
axC.set_xlabel('Predicted task'); axC.set_ylabel('True task'); axC.tick_params(length=0)
for s_ in axC.spines.values(): s_.set_visible(False)
axC.set_title(f'Commonest mix-up: speech\ndigit and vision ({dv} of {errors}\nerrors); speaker never named' if cm[2, 2] == 0 else 'Task confusions (held-out seed)')
for ax, (key, lab) in zip(axB, TESTS[:4]):
    r = DEC[(DEC.test == key) & (DEC.features == 'post-layer')]; ax.axhline(r.chance.iloc[0], color='#8C8C8C', lw=1.2, ls='--', zorder=1)
    for m, mk in (('logistic', 'o'), ('1-NN', 's')):
        g = r[r.model == m].sort_values('checkpoint'); ax.plot(g.checkpoint, g.balanced_accuracy, color=MC[m], marker=mk, ms=3.5, lw=1.3, zorder=3)
    ax.set_ylim(0, 1.0); ax.set_xlim(-6, 106); ax.set_xticks([0, 25, 50, 100]); ax.set_title(lab, fontsize=8)
    if ax is not axB[0]: ax.tick_params(labelleft=False)
axB[0].set_ylabel('Balanced accuracy'); axB[1].set_xlabel('Training done (%)'); axB[1].xaxis.set_label_coords(1.12, -0.2)
fig.text(0.085, 0.425, 'The record is readable from 10% of training on; before training every test sits at chance (dashed)', ha='left', va='top')
for x, y_, s in ((0.0, 0.995, 'a'), (0.62, 0.995, 'b'), (0.0, 0.425, 'c')): fig.text(x, y_, s, fontsize=10, fontweight='bold', va='top')
fig.savefig(FIG / 'census_decoding.png'); plt.close(fig)
print('written:', OUT / 'census_decoding.csv', '|', FIG / 'census_decoding.png')
