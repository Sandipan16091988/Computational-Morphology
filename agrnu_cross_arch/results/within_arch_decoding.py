"""within_arch_decoding.py: naming the task within each architecture (exploratory, not in PREREGISTRATION.md). 21 Dec 2026.

The two within-network task rows of the paper's Section 7.2: for SeqNet, the transformer and the 1D CNN separately, a
classifier names the dataset of runs from a held-out seed, trained on the other four seeds (both losses pooled).
  five datasets         50 runs per architecture, chance 0.20
  lr 0.01 everywhere    charlm, lorenz, mnist_rows only (trained at network learning rate 0.01 in every architecture),
                        30 runs per architecture, chance 0.33, so a learning-rate difference cannot stand in for the task
Census feature: the 6 label shares of each architecture's compared units, as in cross_arch_analysis.py. Classifiers:
logistic regression (C = 1) on standardised shares, and 1-NN with L1 distance. Balanced accuracy; p = (1 + shuffles at
least as good) / 201, from 200 shuffles of the dataset labels within the architecture. Checkpoints 10, 25, 50, 100 %.

Reads results/cross_arch_census_by_checkpoint.csv (written by cross_architecture_runs.py); only reads.
Writes within_arch_dataset_decoding.csv to --out.
  python within_arch_decoding.py                    (the CSV in this script's folder)
  python within_arch_decoding.py --census path\\to\\cross_arch_census_by_checkpoint.csv --out somewhere
Needs numpy, pandas, scikit-learn. About 3 minutes.
"""
import argparse, warnings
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
ap.add_argument('--census', default=str(HERE / 'cross_arch_census_by_checkpoint.csv'))
ap.add_argument('--out', default=str(HERE))
ap.add_argument('--perms', type=int, default=200)
args = ap.parse_args()

C = pd.read_csv(args.census)
SH = ['unchanged', 'V-rectifier', 'rising', 'falling', 'bump', 'wiggle']
MODELS = {'logistic': lambda: make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000)),
          '1-NN': lambda: KNeighborsClassifier(n_neighbors=1, metric='manhattan')}


def loso(F, y, model):
    """balanced accuracy over the five folds of one held-out seed each"""
    yt, yp = [], []
    for s in sorted(F.seed.unique()):
        tr, te = F.seed.values != s, F.seed.values == s
        m = MODELS[model](); m.fit(F.loc[tr, SH].values, y[tr])
        yt.append(y[te]); yp.append(m.predict(F.loc[te, SH].values))
    return balanced_accuracy_score(np.concatenate(yt), np.concatenate(yp))


rng = np.random.default_rng(7)
rows = []
for subset, dss in [('five datasets', ['charlm', 'fsdd_digit', 'lorenz', 'mnist_rows', 'fourwave']),
                    ('lr 0.01 everywhere', ['charlm', 'lorenz', 'mnist_rows'])]:
    for ck in (10, 25, 50, 100):
        for arch in ('seqnet', 'tf', 'tcn'):
            F = C[(C.arch == arch) & (C.ckpt == ck) & C.dataset.isin(dss)].reset_index(drop=True)
            y = F.dataset.values
            for model in MODELS:
                obs = loso(F, y, model)
                null = [loso(F, rng.permutation(y), model) for _ in range(args.perms)]
                p = (1 + sum(n >= obs for n in null)) / (args.perms + 1)
                rows.append(dict(subset=subset, ckpt=ck, arch=arch, model=model, n_runs=len(F),
                                 chance=round(1 / len(dss), 2), bal_acc=round(obs, 3), p=round(p, 3)))
T = pd.DataFrame(rows)
out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
T.to_csv(out / 'within_arch_dataset_decoding.csv', index=False)
print(T.pivot_table(index=['subset', 'model', 'ckpt'], columns='arch', values='bal_acc').to_string())
print('\nlargest p:', T.p.max())
