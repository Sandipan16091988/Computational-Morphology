"""census_phases.py: how AGRNU shapes change in each phase of training, and how reproducible that is,
per task and per objective (loss).

Reads every finished AGRNU run under runs/<task>/agrnu/<size>/<loss>/seed*/ (census.csv, config.json, eval.json,
DONE) of the agrnu_morph folder. The script sits in its results/ folder; or pass the agrnu_morph folder as the first
argument. A phase runs from one recorded checkpoint to the next (train.py CKPT_FRACS: 0, 10, 25, 50 and 100 % of
training today). A 75 % checkpoint, if the grid ever records one, is picked up without any change here.

Writes to results/:
  phases_per_run.csv            one row per run, unit type and phase: units whose label changed (share and count),
                                and the net shift of the census (total-variation distance, start to end of the phase)
  phases_transitions.csv        label transitions (from -> to) per task, loss, size, unit type and phase, summed over
                                seeds, with the share of all changed units that each transition makes up
  phases_census.csv             label shares at each checkpoint, mean and SD over seeds
  phases_repro_checkpoints.csv  per task, loss, size, unit type and checkpoint: seed-to-seed census distance against
                                sampling noise alone (two draws of the same number of units from one census)
  phases_repro_phases.csv       per task, loss, size, unit type and phase: mean and SD over seeds of the change, and
                                the seed-to-seed distance between transition mixes (seeds with >= 5 changed units)
  phases_objectives.csv         where a task and size have runs with more than one loss: distance between runs that
                                differ only in loss, against seed-to-seed distance within each loss; and how often a
                                run's closest run (same task and size) has the same loss
  figures/census_phases.png     a: post-layer units whose label changed in each phase; b: seed-to-seed distance
                                relative to sampling noise at each checkpoint
  figures/census_objectives.png drawn once a task has runs with more than one loss

Usage:  python census_phases.py [path/to/agrnu_morph]
"""
import glob
import itertools
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

LABELS = ["unchanged", "V-rectifier", "rising", "falling", "bump", "wiggle", "flat"]
KEYS = ["task", "size", "loss", "seed"]
TASK_ORDER = ["charlm", "fsdd_digit", "fsdd_speaker", "lorenz", "mnist_rows", "fourwave"]
TNAME = {"charlm": "Text\n(charlm)", "fsdd_digit": "Speech\n(FSDD digit)", "fsdd_speaker": "Speaker\n(FSDD speaker)",
         "lorenz": "Physics\n(Lorenz)", "mnist_rows": "Vision\n(MNIST rows)", "fourwave": "Cross-modal\n(fourwave)"}
LOSS_STYLE = {"cause": "-", "trad": "--"}
LOSS_NAME = {"cause": "cause-side loss", "trad": "traditional loss"}
SIZE_RAMP = ["#9ecae1", "#6baed6", "#3182bd", "#08519c", "#08306b"]
SIZE_MK = ["o", "s", "D", "^", "v"]
MIN_CHANGED = 5      # a seed's transition mix enters the seed-to-seed comparison only with this many changed units
NOISE_DRAWS = 400

plt.rcParams.update({"font.size": 9, "axes.titlesize": 8, "axes.labelsize": 9, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "legend.fontsize": 8, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False, "savefig.dpi": 400,
                     "savefig.bbox": "tight", "axes.titlelocation": "left"})


def tv(a, b):
    return 0.5 * float(np.abs(np.asarray(a, float) - np.asarray(b, float)).sum())


def noise_tv(p, n, rng, draws=NOISE_DRAWS):
    """median distance between two random draws of n units from one census p"""
    p = np.asarray(p, float)
    if n < 1 or p.sum() <= 0:
        return np.nan
    p = p / p.sum()
    a, b = rng.multinomial(n, p, size=draws) / n, rng.multinomial(n, p, size=draws) / n
    return float(np.median(0.5 * np.abs(a - b).sum(1)))


def ordered(values, order):
    return [v for v in order if v in values] + sorted(v for v in values if v not in order)


# ---- loading ------------------------------------------------------------------------------------------------
def load(root):
    rows, skipped = [], []
    for f in sorted(glob.glob(str(root / "runs" / "*" / "agrnu" / "*" / "*" / "seed*" / "census.csv"))):
        d = Path(f).parent
        if not (d / "DONE").exists():
            continue                                   # still training
        task, _, size, loss = d.parts[-5:-1]
        try:
            ev = json.load(open(d / "eval.json"))
            if ev.get("diverged_at_step") is not None:
                skipped.append((d.name, "diverged"))
                continue
        except (OSError, ValueError):
            pass
        c = pd.read_csv(f)
        if c.empty:
            continue
        try:
            steps = int(json.load(open(d / "config.json"))["steps"])
        except (OSError, ValueError, KeyError):
            steps = int(c.step.max())
        c["task"], c["size"], c["loss"] = task, int(size), loss
        c["seed"], c["run"] = int(d.name.split("_")[0][4:]), d.name
        c["ckpt"] = (100 * c.step / steps).round().astype(int)
        c["utype"] = np.where(c.group.str.startswith("post"), "post-layer", "attention")
        rows.append(c)
    if skipped:
        print("left out:", skipped)
    if not rows:
        sys.exit("no finished AGRNU runs with a census found under " + str(root / "runs"))
    return pd.concat(rows, ignore_index=True)


# ---- per run --------------------------------------------------------------------------------------------------
def census_vectors(C):
    """label shares per run, unit type and checkpoint (V), and the number of units behind each (N)"""
    by = KEYS + ["utype", "ckpt"]
    V = C.groupby(by)["shape"].value_counts(normalize=True).unstack(fill_value=0.0)
    V = V.reindex(columns=ordered(set(V.columns), LABELS), fill_value=0.0)
    N = C.groupby(by).size().reindex(V.index)
    return V, N


def phases(C):
    """per run, unit type and phase: share of units whose label changed, net census shift, and transitions"""
    out, trans = [], []
    for (task, size, loss, seed, utype), g in C.groupby(KEYS + ["utype"]):
        W = g.set_index(["group", "head", "unit", "ckpt"])["shape"].unstack("ckpt")
        cks = sorted(W.columns)
        for a, b in zip(cks[:-1], cks[1:]):
            x, y = W[a], W[b]
            ok = x.notna() & y.notna()
            x, y = x[ok], y[ok]
            ch = x != y
            sa, sb = x.value_counts(normalize=True), y.value_counts(normalize=True)
            shift = 0.5 * float(sa.subtract(sb, fill_value=0).abs().sum())
            base = dict(task=task, size=size, loss=loss, seed=seed, utype=utype, phase=f"{a}-{b}", start=a, end=b)
            out.append(dict(**base, n_units=int(ok.sum()), n_changed=int(ch.sum()), changed=float(ch.mean()),
                            census_shift=shift))
            for (fr, to), n in pd.Series(list(zip(x[ch], y[ch]))).value_counts().items():
                trans.append(dict(**base, **{"from": fr, "to": to}, n=int(n)))
    T = pd.DataFrame(trans, columns=KEYS + ["utype", "phase", "start", "end", "from", "to", "n"])
    return pd.DataFrame(out), T


# ---- reproducibility ------------------------------------------------------------------------------------------
def repro_checkpoints(V, N, rng):
    rows = []
    for (task, size, loss, utype, ck), g in V.groupby(level=["task", "size", "loss", "utype", "ckpt"]):
        X = g.values
        if len(X) < 2:
            continue
        d = [tv(X[i], X[j]) for i, j in itertools.combinations(range(len(X)), 2)]
        n = int(np.median(N.loc[g.index]))
        noise = noise_tv(X.mean(0), n, rng) if ck > 0 else np.nan
        med = float(np.median(d))
        rows.append(dict(task=task, loss=loss, size=size, utype=utype, checkpoint=ck, n_seeds=len(X), n_units=n,
                         seed_tv_median=med, seed_tv_max=max(d), noise_tv_median=noise,
                         seed_over_noise=med / noise if noise and noise > 0 else np.nan))
    return pd.DataFrame(rows)


def repro_phases(P, T):
    rows = []
    for (task, size, loss, utype, phase), g in P.groupby(["task", "size", "loss", "utype", "phase"]):
        r = dict(task=task, loss=loss, size=size, utype=utype, phase=phase, start=g.start.iloc[0], end=g.end.iloc[0],
                 n_seeds=len(g), changed_mean=g.changed.mean(), changed_sd=g.changed.std(),
                 n_changed_mean=g.n_changed.mean(), shift_mean=g.census_shift.mean(), shift_sd=g.census_shift.std())
        t = T[(T.task == task) & (T["size"] == size) & (T.loss == loss) & (T.utype == utype) & (T.phase == phase)]
        mix = t.assign(kind=t["from"] + " > " + t["to"]).pivot_table(index="seed", columns="kind", values="n",
                                                                       aggfunc="sum", fill_value=0)
        mix = mix[mix.sum(axis=1) >= MIN_CHANGED]
        mix = mix.div(mix.sum(axis=1), axis=0)
        d = [tv(mix.iloc[i], mix.iloc[j]) for i, j in itertools.combinations(range(len(mix)), 2)]
        r.update(n_seeds_with_mix=len(mix), transition_tv_median=float(np.median(d)) if d else np.nan)
        rows.append(r)
    return pd.DataFrame(rows)


def objectives(V, N, rng):
    """runs of one task, size and unit type that differ only in loss, at every checkpoint after the first"""
    rows = []
    for (task, size, utype, ck), g in V.groupby(level=["task", "size", "utype", "ckpt"]):
        loss = np.array(g.index.get_level_values("loss"))
        if len(set(loss)) < 2 or ck == 0:
            continue
        X = g.values
        pairs = list(itertools.combinations(range(len(X)), 2))
        r = dict(task=task, size=size, utype=utype, checkpoint=ck)
        for lo in ordered(set(loss), list(LOSS_STYLE)):
            d = [tv(X[i], X[j]) for i, j in pairs if loss[i] == loss[j] == lo]
            r[f"seed_tv_median|{lo}"] = float(np.median(d)) if d else np.nan
            r[f"n_seeds|{lo}"] = int((loss == lo).sum())
        cross = [tv(X[i], X[j]) for i, j in pairs if loss[i] != loss[j]]
        r["loss_tv_median"] = float(np.median(cross))
        r["noise_tv_median"] = noise_tv(X.mean(0), int(np.median(N.loc[g.index])), rng)
        D = 0.5 * np.abs(X[:, None] - X[None]).sum(-1)
        np.fill_diagonal(D, np.inf)
        r["closest_run_same_loss"] = float(np.mean(loss[D.argmin(1)] == loss))
        r["chance_same_loss"] = float(np.mean([((loss == l).sum() - 1) / (len(loss) - 1) for l in loss]))
        rows.append(r)
    return pd.DataFrame(rows)


# ---- figures --------------------------------------------------------------------------------------------------
def size_style(sizes):
    sizes = sorted(sizes)
    k = np.linspace(0, len(SIZE_RAMP) - 1, len(sizes)).round().astype(int) if len(sizes) > 1 else [2]
    return {s: (SIZE_RAMP[i], SIZE_MK[j % len(SIZE_MK)]) for j, (s, i) in enumerate(zip(sizes, k))}


def fig_phases(P, Rc, utype="post-layer"):
    P, Rc = P[P.utype == utype], Rc[Rc.utype == utype]
    tasks = ordered(set(P.task), TASK_ORDER)
    sty = size_style(set(P["size"]))
    losses = ordered(set(P.loss), list(LOSS_STYLE))
    fig, axes = plt.subplots(2, len(tasks), figsize=(7.0, 5.0), squeeze=False)
    L, R, gap = 0.09, 0.99, 0.012
    W = (R - L - gap * (len(tasks) - 1)) / len(tasks)
    for i, (y0, hh) in enumerate(((0.55, 0.24), (0.08, 0.24))):
        for j in range(len(tasks)):
            axes[i, j].set_position([L + j * (W + gap), y0, W, hh])
    ends = sorted(set(P.end))
    cks = sorted(c for c in set(Rc.checkpoint) if c > 0)
    ymax_b = max(2.0, float(np.nanmax(Rc.seed_over_noise)) * 1.1) if len(Rc) else 2.0
    for j, t in enumerate(tasks):
        a, b = axes[0, j], axes[1, j]
        for s, (col, mk) in sty.items():
            for lo in losses:
                d = P[(P.task == t) & (P["size"] == s) & (P.loss == lo)]
                if d.empty:
                    continue
                a.scatter(d.end, 100 * d.changed, s=3, color=col, alpha=0.4, lw=0, zorder=1)
                m = d.groupby("end").changed.mean() * 100
                a.plot(m.index, m.values, color=col, ls=LOSS_STYLE.get(lo, ":"), marker=mk, ms=3, lw=1.2, zorder=3)
                r = Rc[(Rc.task == t) & (Rc["size"] == s) & (Rc.loss == lo) & (Rc.checkpoint > 0)].sort_values("checkpoint")
                if not r.empty:
                    b.plot(r.checkpoint, r.seed_over_noise, color=col, ls=LOSS_STYLE.get(lo, ":"), marker=mk, ms=3, lw=1.2)
        b.axhline(1, color="#8C8C8C", lw=0.8, ls=":", zorder=0)
        a.set_title(TNAME.get(t, t))
        a.set_ylim(-3, 103)
        b.set_ylim(0, ymax_b)
        for ax, ticks in ((a, ends), (b, cks)):
            ax.set_xlim(-5, 105)
            ax.set_xticks(ticks)
            ax.set_xticklabels([str(x) if x in (min(ticks), 50, 100) or len(ticks) <= 4 else "" for x in ticks])
        if j:
            a.tick_params(labelleft=False)
            b.tick_params(labelleft=False)
    axes[0, 0].set_ylabel("Units changed\nin phase (%)")
    axes[1, 0].set_ylabel("Seed distance /\nsampling noise")
    axes[0, len(tasks) // 2].set_xlabel("Training at end of phase (%)")
    axes[1, len(tasks) // 2].set_xlabel("Checkpoint (% of training)")
    fig.text(L, 0.995, f"{utype.capitalize()} units: share whose shape label changed in each phase of training",
             ha="left", va="top")
    fig.text(L, 0.415, "Seed-to-seed census distance at each checkpoint, in multiples of sampling noise (dotted: noise)",
             ha="left", va="top")
    handles = [plt.Line2D([], [], color=c, marker=m, ms=3, lw=1.2, label=f"{s // 1000}K") for s, (c, m) in sty.items()]
    handles += [plt.Line2D([], [], color="#4D4D4D", ls=LOSS_STYLE.get(lo, ":"), lw=1.2, label=LOSS_NAME.get(lo, lo))
                for lo in losses]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(L - 0.01, 0.96), ncol=len(handles),
               handlelength=1.8, columnspacing=1.0)
    for y, letter in ((0.995, "a"), (0.415, "b")):
        fig.text(0.0, y, letter, fontsize=10, fontweight="bold", ha="left", va="top")
    return fig


def fig_objectives(O, utype="post-layer"):
    if O.empty:
        return None
    O = O[O.utype == utype]
    if O.empty:
        return None
    pairs = O[["task", "size"]].drop_duplicates()
    tasks = ordered(set(pairs.task), TASK_ORDER)
    sizes = sorted(set(pairs["size"]))
    losses = ordered({c.split("|")[1] for c in O.columns if c.startswith("seed_tv_median|")}, list(LOSS_STYLE))
    H = 1.3 + 1.9 * len(sizes)
    fig = plt.figure(figsize=(7.0, H))
    L, R, gap, row_h, row_gap = 0.10, 0.99, 0.03, 1.2 / H, 0.7 / H
    ncol = max(len(tasks), 3)
    W = (R - L - gap * (ncol - 1)) / ncol
    top = 1 - 1.1 / H
    axes = np.array([[fig.add_axes([L + j * (W + gap), top - (i + 1) * row_h - i * row_gap, W, row_h])
                      for j in range(len(tasks))] for i in range(len(sizes))])
    ymax = 1.1 * float(np.nanmax(O[[c for c in O.columns if "tv_median" in c]].values))
    for i, s in enumerate(sizes):
        for j, t in enumerate(tasks):
            ax = axes[i, j]
            d = O[(O.task == t) & (O["size"] == s)].sort_values("checkpoint")
            if d.empty:
                ax.set_axis_off()
                continue
            for lo in losses:
                ax.plot(d.checkpoint, d[f"seed_tv_median|{lo}"], color="#4D4D4D", ls=LOSS_STYLE.get(lo, ":"),
                        marker="o", ms=3, lw=1.2, label=f"seeds, {LOSS_NAME.get(lo, lo)}")
            ax.plot(d.checkpoint, d.loss_tv_median, color="#D55E00", marker="s", ms=3, lw=1.5, label="between losses")
            ax.plot(d.checkpoint, d.noise_tv_median, color="#8C8C8C", ls=":", lw=1, label="sampling noise")
            ax.set_title(f"{TNAME.get(t, t)}, {s // 1000}K")
            ax.set_xticks(sorted(set(d.checkpoint)))
            ax.set_xlabel("Checkpoint (% of training)")
            ax.set_ylim(0, ymax)
            if j:
                ax.tick_params(labelleft=False)
        axes[i, 0].set_ylabel("Census distance\n(total variation)")
    h, l = next((ax.get_legend_handles_labels() for ax in axes.flat if ax.lines), ([], []))
    fig.legend(h, l, loc="upper left", bbox_to_anchor=(L - 0.01, 1 - 0.3 / H), ncol=len(h), handlelength=1.8)
    fig.text(L, 1.0, f"{utype.capitalize()} units: runs that differ only in loss, against runs that differ only in seed",
             ha="left", va="top")
    return fig


# ---- console summary ------------------------------------------------------------------------------------------
def summary(P, Rc, O):
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 30)
    p = P[P.utype == "post-layer"]
    tab = (p.groupby(["task", "loss", "end"]).changed.mean() * 100).unstack("end")
    tab.columns = [f"{a}-{b}" for a, b in zip([0] + list(tab.columns[:-1]), tab.columns)]
    print("\nPost-layer units whose label changed in each phase (% of units, mean over runs of all sizes):")
    print(tab.round(1).to_string())
    sh = (p.groupby(["task", "loss", "end"]).census_shift.mean()).unstack("end")
    sh.columns = tab.columns
    print("\nNet shift of the post-layer census in each phase (total-variation distance, start to end of phase):")
    print(sh.round(3).to_string())
    r = Rc[(Rc.utype == "post-layer") & (Rc.checkpoint > 0)]
    print("\nSeed-to-seed census distance / sampling noise (post-layer, median over sizes; 1 = noise level):")
    print(r.groupby(["task", "loss", "checkpoint"]).seed_over_noise.median().unstack("checkpoint").round(2).to_string())
    if not O.empty:
        o = O[O.utype == "post-layer"]
        cols = ["task", "size", "checkpoint"] + [c for c in o.columns if c.startswith("seed_tv_median|")] + \
               ["loss_tv_median", "noise_tv_median", "closest_run_same_loss", "chance_same_loss"]
        print("\nObjectives (post-layer): distance between losses against seed-to-seed distance:")
        print(o[cols].round(3).to_string(index=False))
    else:
        print("\nObjectives: no task and size has finished runs with more than one loss yet (the loss block is in tier 2).")


def main():
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
    out = root / "results"
    (out / "figures").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    C = load(root)
    print(f"{C.groupby(KEYS).ngroups} finished AGRNU runs; checkpoints (% of training):", sorted(set(C.ckpt)))
    print("runs per task, loss and size:")
    print(C.groupby(["task", "loss", "size"]).seed.nunique().unstack("size").fillna(0).astype(int).to_string())
    V, N = census_vectors(C)
    P, T = phases(C)
    Rc = repro_checkpoints(V, N, rng)
    Rp = repro_phases(P, T)
    O = objectives(V, N, rng)

    P.to_csv(out / "phases_per_run.csv", index=False)
    tg = T.groupby(["task", "loss", "size", "utype", "phase", "from", "to"]).n.sum().rename("n_units").reset_index()
    tot = P.groupby(["task", "loss", "size", "utype", "phase"]).n_changed.sum().rename("n_changed_all")
    tg = tg.join(tot, on=["task", "loss", "size", "utype", "phase"])
    tg["share_of_changed"] = tg.n_units / tg.n_changed_all
    tg.to_csv(out / "phases_transitions.csv", index=False)
    cen = V.groupby(level=["task", "loss", "size", "utype", "ckpt"]).agg(["mean", "std"])
    cen.columns = [f"{a}|{b}" for a, b in cen.columns]
    cen.insert(0, "n_seeds", V.groupby(level=["task", "loss", "size", "utype", "ckpt"]).size())
    cen.reset_index().to_csv(out / "phases_census.csv", index=False)
    Rc.to_csv(out / "phases_repro_checkpoints.csv", index=False)
    Rp.to_csv(out / "phases_repro_phases.csv", index=False)
    O.to_csv(out / "phases_objectives.csv", index=False)

    fig = fig_phases(P, Rc)
    fig.savefig(out / "figures" / "census_phases.png")
    plt.close(fig)
    fig = fig_objectives(O)
    if fig is not None:
        fig.savefig(out / "figures" / "census_objectives.png")
        plt.close(fig)
    summary(P, Rc, O)
    print("\nwritten to", out)


if __name__ == "__main__":
    main()
