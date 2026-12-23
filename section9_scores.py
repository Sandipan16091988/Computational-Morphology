"""Rebuild the objective, retrodiction and training-loss comparisons of Section 9 and the
Supporting information (S1 rows, S5) from the run files, and check them against the paper.

Reads only: agrnu_morph (grid), agrnu_cross_arch (two new networks), agrnu_lr_confound
(learning-rate block). Trains nothing. Writes CSV tables to section9_results/ beside this script.

    python section9_scores.py            # archive = the folder this script sits in
    python section9_scores.py E:/AGRNUARCHIVE
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

ROOT = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
GR, XA, LR = (os.path.join(ROOT, d) for d in ("agrnu_morph", "agrnu_cross_arch", "agrnu_lr_confound"))
OUT = os.path.join(ROOT, "section9_results")
os.makedirs(OUT, exist_ok=True)

# main score and retrodiction score of each task (as in cross_arch_analysis.py)
PRIMARY = dict(charlm="val_bpc_clean", fsdd_digit="test_acc_clean", lorenz="next_r2_clean",
               mnist_rows="test_acc_clean", fourwave="future_n05")
RETRO = dict(charlm="retro_acc_clean", fsdd_digit="retro_r2_clean", lorenz="retro_r2_clean",
             mnist_rows="retro_r2_clean")
NAME = dict(charlm="Text", fsdd_digit="Speech digit", lorenz="Physics", mnist_rows="Vision", fourwave="Cross-modal")


def retro(ds, ev):
    """Cross-modal: worst read-out of the past wave over the trained states t = 50-59, noise 0.05."""
    if ds == "fourwave":
        return min(ev["curves_t40_59"]["n05"]["type_readout"][10:])
    return ev[RETRO[ds]]


def load_run(d, source):
    cfg = json.load(open(os.path.join(d, "config.json")))
    ev = json.load(open(os.path.join(d, "eval.json")))
    ds = cfg.get("dataset", cfg.get("task"))
    return dict(source=source, run_id=cfg["run_id"], dataset=ds, arch=cfg.get("arch", "seqnet"),
                act=cfg.get("act", "agrnu"), size=int(cfg.get("size", 0)), loss=cfg["loss"],
                seed=int(cfg["seed"]), lr=round(float(cfg["lr_net"]), 6),
                main=ev[PRIMARY[ds]], retro=retro(ds, ev), diverged=ev.get("diverged_at_step"))


def done_runs(pattern):
    return [os.path.dirname(p) for p in glob.glob(pattern, recursive=True)]


def welch(a, b):
    return stats.ttest_ind(a, b, equal_var=False).pvalue


checks = []


def check(what, paper, value, fmt="{:.3f}"):
    """paper: the number as printed in the paper; value: the rebuilt number, rounded the same way."""
    shown = fmt.format(value) if not isinstance(value, str) else value
    checks.append(dict(item=what, paper=paper, rebuilt=shown, match=str(paper) == shown))


# ------------------------------------------------------------------ 1. grid objective block (Section 9.4)
gm = pd.read_csv(os.path.join(GR, "manifest.csv"))
sel = gm[(gm["size"] == 50000) & gm.task.isin(["charlm", "fsdd_digit", "lorenz", "fourwave"])
         & gm.act.isin(["agrnu", "agrnu_frozen", "gelu"]) & (gm.status == "done")]
G = pd.DataFrame([load_run(os.path.join(GR, "runs", p), "grid") for p in sel.path])
assert len(G) == 4 * 3 * 2 * 5, f"objective block: expected 120 runs, found {len(G)}"
rows = []
for (ds, act), g in G.groupby(["dataset", "act"]):
    c, t = g[g.loss == "cause"], g[g.loss == "trad"]
    rows.append(dict(task=NAME[ds], act=act, main_cause=c.main.mean(), main_trad=t.main.mean(), p_main=welch(c.main, t.main),
                     retro_cause=c.retro.mean(), retro_trad=t.retro.mean(), p_retro=welch(c.retro, t.retro)))
OB = pd.DataFrame(rows)
OB.to_csv(os.path.join(OUT, "objective_block_50K.csv"), index=False)
a = OB[OB.act == "agrnu"].set_index("task")
check("9.4 text retrodiction, cause-side (% named)", "98%", f"{100 * a.loc['Text', 'retro_cause']:.0f}%", "{}")
check("9.4 text retrodiction, traditional", "20%", f"{100 * a.loc['Text', 'retro_trad']:.0f}%", "{}")
check("9.4 text bits per character, cause-side", "2.69", a.loc["Text", "main_cause"], "{:.2f}")
check("9.4 text bits per character, traditional", "2.56", a.loc["Text", "main_trad"], "{:.2f}")
check("9.4 speech digit retrodiction R², cause-side", "0.91", a.loc["Speech digit", "retro_cause"], "{:.2f}")
check("9.4 speech digit retrodiction R², traditional", "0.39", a.loc["Speech digit", "retro_trad"], "{:.2f}")
check("9.4 speech digit accuracy, cause-side", "0.986", a.loc["Speech digit", "main_cause"])
check("9.4 speech digit accuracy, traditional", "0.990", a.loc["Speech digit", "main_trad"])
check("9.4 physics retrodiction R², cause-side", "0.998", a.loc["Physics", "retro_cause"])
check("9.4 physics retrodiction R², traditional", "0.78", a.loc["Physics", "retro_trad"], "{:.2f}")
check("9.4 physics next-state R², cause-side", "0.9961", a.loc["Physics", "main_cause"], "{:.4f}")
check("9.4 physics next-state R², traditional", "0.9963", a.loc["Physics", "main_trad"], "{:.4f}")
three = OB[OB.task.isin(["Text", "Speech digit", "Physics"])]
trad_as_good = [(r.main_trad <= r.main_cause) if t == "Text" else (r.main_trad >= r.main_cause) for t, r in a.iterrows()]
check("9.4 AGRNU: traditional equal or better on all 4 tasks", "True", str(bool(all(trad_as_good))), "{}")
fg = three[three.act.isin(["agrnu_frozen", "gelu"])]
check("9.4 frozen AGRNU and GELU: retrodiction gain, largest p", "≤ 0.002", f"≤ {np.ceil(fg.p_retro.max() * 1000) / 1000:.3f}"
      if fg.p_retro.max() <= 0.002 else f"{fg.p_retro.max():.4f}", "{}")
check("9.4 frozen AGRNU and GELU: retrodiction higher with cause-side", "True", str(bool((fg.retro_cause > fg.retro_trad).all())), "{}")
gap = (OB[OB.task == "Text"].set_index("act").eval("main_cause - main_trad"))
check("9.4 text: traditional better by (bits per character, 3 activations)", "0.13 to 0.20", f"{gap.min():.2f} to {gap.max():.2f}", "{}")

# ------------------------------------------------------------------ 2. three architectures (Section 9.4, S5)
X = [load_run(d, "new") for d in done_runs(os.path.join(XA, "runs", "**", "DONE"))]
gsel = gm[gm.task.isin(PRIMARY) & (gm.act == "agrnu") & (gm["size"] == 50000) & (gm.status == "done")]
X += [load_run(os.path.join(GR, "runs", p), "grid") for p in gsel.path]
X = pd.DataFrame(X)
assert len(X) == 150, f"three architectures: expected 150 runs, found {len(X)}"
rows = []
for (ds, arch), g in X.groupby(["dataset", "arch"]):
    c, t = g[g.loss == "cause"], g[g.loss == "trad"]
    assert len(c) == 5 and len(t) == 5, (ds, arch, len(c), len(t))
    rows.append(dict(task=NAME[ds], arch=arch, main_cause=c.main.mean(), main_trad=t.main.mean(), p_main=welch(c.main, t.main),
                     retro_cause=c.retro.mean(), retro_trad=t.retro.mean(), p_retro=welch(c.retro, t.retro)))
S5 = pd.DataFrame(rows)
S5.to_csv(os.path.join(OUT, "S5_three_architectures.csv"), index=False)
print("\nS5. Learned AGRNU at 50K, mean of 5 seeds, cause-side / traditional")
order = ["Text", "Speech digit", "Physics", "Vision", "Cross-modal"]
for col in ("main", "retro"):
    T = S5.pivot(index="task", columns="arch").reindex(order)
    print(f"\n{col}:")
    for task in order:
        print(f"  {task:13s}", "  ".join(f"{arch}: {T.loc[task, (col + '_cause', arch)]:.3f} / {T.loc[task, (col + '_trad', arch)]:.3f}"
                                        for arch in ("seqnet", "tf", "tcn")))
# the S5 table as printed in the paper
PAPER_S5 = {  # task: {arch: (main cause, main trad, retro cause, retro trad)}
    "Text": dict(seqnet=("2.686", "2.559", "0.978", "0.204"), tf=("2.626", "2.476", "0.969", "0.171"), tcn=("2.589", "2.517", "0.998", "0.195")),
    "Speech digit": dict(seqnet=("0.986", "0.990", "0.909", "0.387"), tf=("0.990", "0.993", "0.915", "0.629"), tcn=("0.984", "0.984", "0.955", "0.596")),
    "Physics": dict(seqnet=("0.996", "0.996", "0.998", "0.780"), tf=("0.996", "0.996", "0.996", "0.508"), tcn=("0.997", "0.997", "0.999", "0.919")),
    "Vision": dict(seqnet=("0.984", "0.982", "0.735", "0.246"), tf=("0.985", "0.980", "0.918", "0.306"), tcn=("0.980", "0.981", "0.935", "0.476")),
    "Cross-modal": dict(seqnet=("0.995", "0.997", None, None), tf=("0.997", "0.998", None, None), tcn=("0.996", "0.998", None, None)),
}
S5i = S5.set_index(["task", "arch"])
for task, d in PAPER_S5.items():
    for arch, vals in d.items():
        r = S5i.loc[(task, arch)]
        for name, pv, v in zip(("main cause", "main trad", "retro cause", "retro trad"), vals,
                               (r.main_cause, r.main_trad, r.retro_cause, r.retro_trad)):
            if pv is not None:
                check(f"S5 {task}, {arch}, {name}", pv, v)
txt = S5[S5.task == "Text"].set_index("arch")
cost = txt.main_cause - txt.main_trad
check("9.4 text cost of cause-side, three networks (bits per character)", "0.07 to 0.15", f"{cost.min():.2f} to {cost.max():.2f}", "{}")
check("9.4 text cost: largest p, three networks", "≤ 0.0013", f"≤ {np.ceil(txt.p_main.max() * 10000) / 10000:.4f}", "{}")
other = S5[S5.task != "Text"]
check("9.4 other main scores change by at most", "0.005", f"{(other.main_cause - other.main_trad).abs().max():.3f}", "{}")
check("9.4 retrodiction higher with cause-side in all 15 cells", "True", str(bool((S5.retro_cause > S5.retro_trad).all())), "{}")
check("9.4 retrodiction gain: largest p, 15 cells", "≤ 6.1e-05", f"≤ {np.ceil(S5.p_retro.max() * 1e6) / 1e6:.1e}", "{}")
check("9.4 text bits per character, CNN, cause-side", "2.59", txt.loc["tcn", "main_cause"], "{:.2f}")
check("9.4 text bits per character, transformer, cause-side", "2.63", txt.loc["tf", "main_cause"], "{:.2f}")
check("9.4 text bits per character, SeqNet, cause-side", "2.69", txt.loc["seqnet", "main_cause"], "{:.2f}")
check("S1 the cause-side objective keeps the past: text", "98% against 20%",
      f"{100 * a.loc['Text', 'retro_cause']:.0f}% against {100 * a.loc['Text', 'retro_trad']:.0f}%", "{}")

# ------------------------------------------------------------------ 3. learning-rate block (S5, last paragraph)
L = pd.DataFrame([load_run(d, "lr") for d in done_runs(os.path.join(LR, "runs", "**", "DONE"))])
assert len(L) == 60 and set(L.lr) == {0.003}, f"learning-rate block: {len(L)} runs at {sorted(set(L.lr))}"
ref = X[X.dataset.isin(["charlm", "lorenz"])]
rows = []
for (ds, arch, loss), g in L.groupby(["dataset", "arch", "loss"]):
    r = ref[(ref.dataset == ds) & (ref.arch == arch) & (ref.loss == loss)]
    worse = (g.main.mean() > r.main.mean()) if ds == "charlm" else (g.main.mean() < r.main.mean())
    rows.append(dict(task=NAME[ds], arch=arch, loss=loss, main_lr0003=g.main.mean(), main_lr001=r.main.mean(), worse_at_0003=worse,
                     p_main=welch(g.main, r.main), retro_lr0003=g.retro.mean()))
LB = pd.DataFrame(rows)
LB.to_csv(os.path.join(OUT, "lr_block_scores.csv"), index=False)
check("S5 at 0.003 every main score is worse", "True", str(bool(LB.worse_at_0003.all())), "{}")
check("S5 at 0.003: largest p", "≤ 0.004", f"≤ {np.ceil(LB.p_main.max() * 1000) / 1000:.3f}", "{}")
s = LB[(LB.task == "Text") & (LB.arch == "seqnet") & (LB.loss == "cause")].iloc[0]
check("S5 text, SeqNet, cause-side, bits per character at 0.003", "3.07", s.main_lr0003, "{:.2f}")
tr = LB[LB.task == "Text"]
check("S5 text retrodiction at 0.003, cause-side, three networks", "0.94 to 1.00",
      f"{tr[tr.loss == 'cause'].retro_lr0003.min():.2f} to {tr[tr.loss == 'cause'].retro_lr0003.max():.2f}", "{}")
check("S5 text retrodiction at 0.003, traditional, three networks", "0.17 to 0.22",
      f"{tr[tr.loss == 'trad'].retro_lr0003.min():.2f} to {tr[tr.loss == 'trad'].retro_lr0003.max():.2f}", "{}")

# ------------------------------------------------------------------ 4. training loss, AGRNU against GELU (S1)
WIN = {"10%": (0.0, 0.1), "25%": (0.1, 0.25), "50%": (0.25, 0.5), "end": (0.9, 1.0)}
rows = []
for _, r in gm[gm.act.isin(["agrnu", "gelu"]) & (gm.status == "done")].iterrows():
    lg = pd.DataFrame([json.loads(x) for x in open(os.path.join(GR, "runs", r.path, "log.jsonl"))])
    f = lg.step / int(r.steps)
    rows.append(dict(task=r.task, act=r.act, size=int(r["size"]), loss=r.loss, seed=int(r.seed),
                     **{k: lg.loss[(f >= lo) & (f <= hi)].mean() for k, (lo, hi) in WIN.items()}))
T = pd.DataFrame(rows)
m = T.groupby(["task", "size", "loss", "act"])[list(WIN)].mean().unstack("act")
gap = pd.DataFrame({k: m[(k, "agrnu")] - m[(k, "gelu")] for k in WIN}).dropna()  # positive: AGRNU's loss above GELU's
gap = gap[~((gap.index.get_level_values("task") == "fourwave") & (gap.index.get_level_values("loss") == "trad"))]  # GELU failed there
gap.reset_index().to_csv(os.path.join(OUT, "training_loss_agrnu_minus_gelu.csv"), index=False)
b25, aend = gap["25%"] > 0, gap["end"] < 0
check("S1 training loss: settings compared", "24", str(len(gap)), "{}")
check("S1 training loss: AGRNU behind GELU at 25%", "17", str(int(b25.sum())), "{}")
check("S1 training loss: AGRNU ahead at the end", "8", str(int(aend.sum())), "{}")
both = sorted(f"{t} {s // 1000}K {l}" for (t, s, l) in gap[b25 & aend].index)
print("\nbehind at 25% and ahead at the end:", both)
idx = gap[b25 & aend].index
sizes = {t: sorted({s // 1000 for (tt, s, l) in idx if tt == t}) for t in {tt for (tt, s, l) in idx}}
check("S1 behind at 25% and ahead at the end: text 20K-100K, vision 50K-100K", "{'charlm': [20, 50, 100], 'mnist_rows': [50, 100]}",
      str(dict(sorted(sizes.items()))), "{}")

# ------------------------------------------------------------------ report
C = pd.DataFrame(checks)
C.to_csv(os.path.join(OUT, "checks_against_paper.csv"), index=False)
pd.set_option("display.width", 220)
pd.set_option("display.max_colwidth", 70)
print("\nChecks against the paper:")
print(C.to_string(index=False))
print(f"\n{int(C.match.sum())} of {len(C)} printed numbers rebuilt exactly; tables in {OUT}")
