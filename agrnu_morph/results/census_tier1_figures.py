"""Tier-1 AGRNU shape census: how it evolves through training, and how consistent it is.

Reads runs/<task>/agrnu/<size>/cause/seed*/census.csv (sizes up to 20K) from the
agrnu_morph folder (this script sits in its results/ folder), and writes to results/:
  figures/tier1_census_evolution.png, figures/tier1_census_reproducibility.png,
  tier1_census_final_postlayer.csv, tier1_census_pair_distances_postlayer.csv

Usage:  python census_tier1_figures.py [path/to/agrnu_morph]
"""
import glob
import itertools
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.transforms as mtr
import numpy as np
import pandas as pd

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
RUNS, OUT = ROOT / "runs", ROOT / "results"
(OUT / "figures").mkdir(parents=True, exist_ok=True)

SH = ["unchanged", "V-rectifier", "rising", "falling", "bump", "wiggle"]
TASKS = ["charlm", "fsdd_digit", "lorenz", "mnist_rows", "fourwave"]
TNAME = {"charlm": "Text (charlm)", "fsdd_digit": "Speech (FSDD digit)", "lorenz": "Physics (Lorenz)",
         "mnist_rows": "Vision (MNIST rows)", "fourwave": "Cross-modal (fourwave)"}
TN2 = {k: v.replace(" (", "\n(") for k, v in TNAME.items()}
SHAPE_COL = {"V-rectifier": "#0072B2", "rising": "#E69F00", "falling": "#009E73", "bump or wiggle": "#CC79A7", "unchanged": "#8C8C8C"}
SHAPE_MK = {"V-rectifier": "o", "rising": "^", "falling": "v", "bump or wiggle": "s", "unchanged": "x"}
SIZE_COL = {5000: "#9ecae1", 10000: "#4292c6", 20000: "#08306b"}
SIZE_MK = {5000: "o", 10000: "s", 20000: "D"}
plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "legend.fontsize": 8, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "savefig.dpi": 400, "savefig.bbox": "tight", "axes.titlelocation": "left"})
rng = np.random.default_rng(0)

# ---- load -------------------------------------------------------------------
rows = []
for f in sorted(glob.glob(str(RUNS / "*" / "agrnu" / "*" / "cause" / "seed*" / "census.csv"))):
    p = Path(f)
    size = int(p.parts[-4])
    if size > 20000 or not (p.parent / "DONE").exists():
        continue
    d = pd.read_csv(f)
    d["task"], d["size"], d["seed"] = p.parts[-6], size, int(p.parent.name.split("_")[0][4:])
    rows.append(d)
C = pd.concat(rows, ignore_index=True)
C["frac"] = C.step / C.groupby(["task", "size"]).step.transform("max")
C["layer"] = np.where(C.group.str.startswith("post"), "post-layer", "attention q/k")
F = C[C.frac == 1]
FP, FA = F[F.layer == "post-layer"], F[F.layer != "post-layer"]
print("runs:", C.groupby(["task", "size", "seed"]).ngroups)


def comp(d):
    t = d.groupby(["task", "size", "seed", "frac"])["shape"].value_counts(normalize=True).unstack(fill_value=0)
    return t.reindex(columns=SH, fill_value=0)


def vec(d):
    t = d.groupby(["task", "size", "seed"])["shape"].value_counts(normalize=True).unstack(fill_value=0)
    return t.reindex(columns=SH, fill_value=0)


def pair_tv(V):
    out = []
    for (a, va), (b, vb) in itertools.combinations(V.iterrows(), 2):
        rel = "seed only" if a[:2] == b[:2] else "size only" if a[0] == b[0] else "task only" if a[1] == b[1] else None
        if rel:
            out.append(dict(rel=rel, tv=0.5 * np.abs(va.values - vb.values).sum(), a=str(a), b=str(b)))
    return pd.DataFrame(out)


def nn_acc(V):
    X, idx = V.values, V.index
    D = 0.5 * np.abs(X[:, None] - X[None]).sum(-1)
    np.fill_diagonal(D, 9)
    any_run = np.mean([idx[i][0] == idx[j][0] for i, j in enumerate(D.argmin(1))])
    for i in range(len(idx)):
        for j in range(len(idx)):
            if idx[i][:2] == idx[j][:2]:
                D[i, j] = 9
    other_size = np.mean([idx[i][0] == idx[j][0] for i, j in enumerate(D.argmin(1))])
    return any_run, other_size


def fold(P):
    Q = P.copy()
    Q["bump or wiggle"] = Q.pop("bump") + Q.pop("wiggle")
    Q = (Q * 100).reset_index()
    Q["pct"] = (Q.frac * 100).round().astype(int)
    return Q


# ---- figure 1: evolution ------------------------------------------------------
Qp, Qa = fold(comp(C[C.layer == "post-layer"])), fold(comp(C[C.layer != "post-layer"]))
Qa["moved"] = 100 - Qa["unchanged"]
xs = [0, 10, 25, 50, 100]
fig, axes = plt.subplots(2, 5, figsize=(7.0, 4.8), sharex=True)
L, R, gap = 0.10, 0.99, 0.012
W = (R - L - 4 * gap) / 5
for i, (y0, hh) in enumerate(((0.555, 0.235), (0.10, 0.25))):
    for j in range(5):
        axes[i, j].set_position([L + j * (W + gap), y0, W, hh])
for j, t in enumerate(TASKS):
    ax = axes[0, j]
    d = Qp[(Qp.task == t) & (Qp["size"] == 10000)]
    for k, (sh, col) in enumerate(SHAPE_COL.items()):
        ax.scatter(d.pct + (k - 2) * 0.9, d[sh], s=3, color=col, alpha=0.35, lw=0, zorder=1)
        m = d.groupby("pct")[sh].mean()
        ax.plot(m.index, m.values, color=col, lw=1.3, marker=SHAPE_MK[sh], ms=3.2, zorder=3, label=sh,
                mfc="white" if sh == "unchanged" else col)
    ax.set_title(TNAME[t], fontsize=8)
    ax.set_ylim(-3, 103)
    ax.set_xticks(xs)
    ax = axes[1, j]
    d = Qa[Qa.task == t]
    for sz, g in d.groupby("size"):
        ax.scatter(g.pct, g.moved, s=3, color=SIZE_COL[sz], alpha=0.4, lw=0, zorder=1)
        m = g.groupby("pct").moved.mean()
        ax.plot(m.index, m.values, color=SIZE_COL[sz], lw=1.3, marker=SIZE_MK[sz], ms=3.2, zorder=3, label=f"{sz // 1000}K")
    ax.set_ylim(-2, 62)
    ax.set_xticks(xs)
    ax.set_xticklabels(["0", "", "25", "50", "100"])
    if j:
        axes[0, j].tick_params(labelleft=False)
        axes[1, j].tick_params(labelleft=False)
axes[0, 0].set_ylabel("Post-layer units (%)")
axes[1, 0].set_ylabel("Attention units\nthat moved (%)")
for ax in axes[1]:
    ax.set_xlabel("Training done (%)")
fig.text(L, 0.995, "Post-layer units take most of their shapes in the first quarter of training and keep them;\n"
         "fourwave keeps changing until mid-training (10K models, 5 seeds)", ha="left", va="top")
fig.text(L, 0.465, "Attention units move far less, most in text; larger models move fewer (not in vision)", ha="left", va="top")
h, lab = axes[0, 0].get_legend_handles_labels()
fig.legend(h, lab, loc="upper left", bbox_to_anchor=(L - 0.012, 0.905), ncol=5, handlelength=1.6, columnspacing=1.2)
h, lab = axes[1, 0].get_legend_handles_labels()
fig.legend(h, lab, loc="upper left", bbox_to_anchor=(L - 0.012, 0.435), ncol=3, handlelength=1.6, columnspacing=1.2)
for ax, letter, dy in ((axes[0, 0], "a", 1.86), (axes[1, 0], "b", 1.46)):
    ax.text(-0.36, dy, letter, transform=ax.transAxes, fontsize=10, fontweight="bold", ha="left", va="bottom")
fig.savefig(OUT / "figures" / "tier1_census_evolution.png")
plt.close(fig)

# ---- figure 2: consistency ----------------------------------------------------
VP = vec(FP)
TP = pair_tv(VP)
VP.to_csv(OUT / "tier1_census_final_postlayer.csv")
TP.to_csv(OUT / "tier1_census_pair_distances_postlayer.csv", index=False)
n_post = FP.groupby(["task", "size", "seed"]).size().groupby(["task", "size"]).first()
noise = []
for (t, s), g in VP.groupby(level=[0, 1]):
    p, n = g.mean().values, int(n_post[(t, s)])
    noise += [0.5 * np.abs(rng.multinomial(n, p) / n - rng.multinomial(n, p) / n).sum() for _ in range(200)]
tv_sets = {"noise": np.array(noise), **{r: TP[TP.rel == r].tv.values for r in ("seed only", "size only", "task only")}}
REL = [("noise", "sampling\nnoise alone"), ("seed only", "other seed"), ("size only", "other size"), ("task only", "other task")]
NN = {nm: nn_acc(vec(d)) for nm, d in (("post-layer", FP), ("attention", FA), ("all units", F))}
chance = np.mean([(np.array([k[0] for k in VP.index]) == i[0]).sum() - 1 for i in VP.index]) / (len(VP) - 1)
print("median census distance:", {k: round(float(np.median(v)), 3) for k, v in tv_sets.items()})
print("closest run is same task (any run, other sizes):", {k: tuple(round(x, 3) for x in v) for k, v in NN.items()},
      "chance", round(chance, 3))

STACK = ["V-rectifier", "rising", "falling", "bump or wiggle", "unchanged"]
SC = {**SHAPE_COL, "unchanged": "#D9D9D9"}
VPf = VP.copy()
VPf["bump or wiggle"] = VPf.pop("bump") + VPf.pop("wiggle")
VPf = VPf[STACK] * 100
fig = plt.figure(figsize=(7.0, 5.1))
axA = fig.add_axes([0.095, 0.62, 0.79, 0.27])
axB = fig.add_axes([0.115, 0.09, 0.47, 0.29])
axC = fig.add_axes([0.71, 0.09, 0.27, 0.29])
x, xpos, size_ticks, task_mid = 0.0, [], [], {}
for t in TASKS:
    start = x
    for sz in (5000, 10000, 20000):
        if (t, sz) not in VPf.index.droplevel(2):
            continue
        s0 = x
        for sd in VPf.loc[(t, sz)].index:
            xpos.append(((t, sz, sd), x))
            x += 1
        size_ticks.append(((s0 + x - 1) / 2, f"{sz // 1000}K"))
        x += 0.7
    task_mid[t] = (start + x - 1.7) / 2
    x += 1.6
for key, xp in xpos:
    bot = 0
    for sh in STACK:
        v = VPf.loc[key, sh]
        axA.bar(xp, v, bottom=bot, width=0.85, color=SC[sh], lw=0)
        bot += v
axA.set_xlim(-0.8, x - 1.4)
axA.set_ylim(0, 100)
axA.set_ylabel("Post-layer units (%)")
axA.set_xticks([p for p, _ in size_ticks])
axA.set_xticklabels([s for _, s in size_ticks])
axA.tick_params(axis="x", length=0)
tr = mtr.blended_transform_factory(axA.transData, axA.transAxes)
for t, m in task_mid.items():
    axA.text(m, -0.15, TN2[t], transform=tr, ha="center", va="top", fontsize=8)
last_key, last = xpos[-1]
bot = 0
for sh in STACK:
    v = VPf.loc[last_key, sh]
    if v > 0:
        axA.text(last + 1.2, bot + v / 2, sh, fontsize=7, va="center", ha="left",
                 color={"unchanged": "#6B6B6B", "rising": "#9A6200", "bump or wiggle": "#A8508A"}.get(sh, SHAPE_COL[sh]))
    bot += v
axA.set_title("Each task has its own post-layer census, and its seeds give nearly the same one")
bp = axB.boxplot([tv_sets[k] for k, _ in REL], positions=range(4), widths=0.55, showfliers=False, patch_artist=True,
                 medianprops=dict(color="black", lw=1.4), whiskerprops=dict(lw=0.8), capprops=dict(lw=0.8))
for i, b in enumerate(bp["boxes"]):
    b.set_facecolor("white" if i else "#EFEFEF")
    b.set_edgecolor("#4D4D4D")
    b.set_lw(0.8)
    b.set_hatch("" if i else "////")
for i, k in enumerate(["seed only", "size only", "task only"]):
    v = tv_sets[k]
    axB.scatter(i + 1 + np.random.default_rng(1).uniform(-0.2, 0.2, len(v)), v, s=2.5, color="#4D4D4D", alpha=0.35, lw=0, zorder=1)
axB.set_xticks(range(4))
axB.set_xticklabels([lab for _, lab in REL])
axB.set_ylabel("Census distance\n(total variation)")
axB.set_ylim(-0.01, 0.75)
axB.set_xlim(-0.55, 3.55)
axB.set_title("Seeds differ little more than sampling noise")
axB.text(0.02, 0.97, "\u2193 lower = more alike", transform=axB.transAxes, fontsize=8, color="#6B6B6B", va="top")
for i, r in enumerate(NN):
    a1, a2 = NN[r]
    axC.plot([a2, a1], [i, i], color="#BDBDBD", lw=1, zorder=1)
    axC.scatter(a1, i, s=22, color="#252525", zorder=3, label="any run" if i == 0 else None)
    axC.scatter(a2, i, s=22, facecolor="white", edgecolor="#252525", lw=1, zorder=3, label="runs of other sizes" if i == 0 else None)
axC.axvline(chance, color="#8C8C8C", ls=":", lw=1)
axC.text(chance + 0.017, 2.45, "chance", fontsize=7, color="#6B6B6B", va="center")
axC.set_yticks(range(3))
axC.set_yticklabels(list(NN))
axC.set_ylim(2.7, -1.5)
axC.set_xlim(0, 1.0)
axC.set_xlabel("Closest run is the same task")
axC.set_title("Runs sit nearest their own task")
axC.legend(loc="upper left", fontsize=7, handletextpad=0.3, borderaxespad=0.1, ncol=2, columnspacing=0.8, bbox_to_anchor=(-0.02, 1.0))
for ax, letter, dx, dy in ((axA, "a", -0.085, 1.06), (axB, "b", -0.20, 1.07), (axC, "c", -0.36, 1.07)):
    ax.text(dx, dy, letter, transform=ax.transAxes, fontsize=10, fontweight="bold", ha="left", va="bottom")
fig.savefig(OUT / "figures" / "tier1_census_reproducibility.png")
plt.close(fig)
print("written to", OUT)
