"""Build every table and figure of the paper from results/raw.

    python -m stats.report

Tables are written to papers/paper/tables/*.tex (and .csv), figures to
papers/paper/figures/*.pdf (and .png), and the headline numbers quoted in the
text to papers/paper/numbers.json. A step whose input is missing is skipped
with a message, so the report can be rebuilt while experiments are running.

REPORT_RAW and REPORT_OUT read from and write to other folders, e.g. for a SCIP run:
    REPORT_RAW=results/raw_scip REPORT_OUT=results/report_scip python -m stats.report
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from stats.style import FAMILY, MUTED, WIDTH, count, num, pct, save, sci, secs, latex_table, use_paper_style  # noqa: E402

import os  # noqa: E402

RAW = Path(os.environ.get("REPORT_RAW", ROOT / "results" / "raw"))  # REPORT_RAW: build from another results folder
PAPER = Path(os.environ.get("REPORT_OUT", ROOT / "papers" / "paper"))  # REPORT_OUT: write elsewhere
TABLES, FIGURES = PAPER / "tables", PAPER / "figures"
NUMBERS: dict = {}
TOLS = (1e-5, 1e-3, 1e-2)


def read(name: str) -> pd.DataFrame:
    return pd.read_csv(RAW / f"{name}.csv")


def feasible_at(df: pd.DataFrame, tol: float) -> pd.Series:
    """Feasibility recomputed at another tolerance from the stored residuals."""
    return df["found"].astype(bool) & (df["max_violation"] <= tol) & (df["cardinality"] == 0)


def gap_stats(df: pd.DataFrame) -> dict:
    """Mean and median objective gap over the instances where the method is feasible."""
    g = df.loc[df["feasible"].astype(bool), "gap"]
    return {"gap_mean": g.mean(), "gap_median": g.median(), "gap_p90": g.quantile(0.9) if len(g) else np.nan}


# --------------------------------------------------------------------------- #
# Datasets
# --------------------------------------------------------------------------- #
def datasets() -> None:
    info = json.loads((RAW / "datasets.json").read_text())
    desc = {
        "train": "synthetic, $N \\in \\{50, 100\\}$, all levels", "val": "as train", "test": "as train (in-distribution)",
        "test_n200": "synthetic, $N = 200$, factor level", "test_n300": "synthetic, $N = 300$, factor level",
        "ood_collinear": "loading correlation 0.85--0.98", "ood_cardinality": "$K/N$ in 0.32--0.45",
        "ood_regime": "$2\\times$ volatility, concentrated benchmark", "real_train": "Nasdaq-100, to 2025-06-30",
        "real_test": "Nasdaq-100, from 2025-07-01",
    }  # fmt: skip
    rows = [{"Dataset": k.replace("_", "-"), "Description": desc.get(k, ""), "Generated": v["generated"],
             "Feasible": v["feasible"], "Proven optimal": v["proven_optimal"],
             "Numerical retries": info[k].get("numerical_retries", 0)} for k in desc if k in info for v in [info[k]]]  # fmt: skip
    df = pd.DataFrame(rows)
    latex_table(df, TABLES / "datasets", align="llrrrr")
    NUMBERS["datasets"] = info


# --------------------------------------------------------------------------- #
# Section 3.1: MIP baseline
# --------------------------------------------------------------------------- #
CONFIG_NAME = {
    "bigm-bb": "Big-M, branch-and-bound", "bigm-bc": "Big-M, branch-and-cut",
    "split-bb": "Split, branch-and-bound", "split-bc": "Split, branch-and-cut",
    "perspective-bb": "Perspective, branch-and-bound", "perspective-bc": "Perspective, branch-and-cut",
}  # fmt: skip


def mip_baseline() -> None:
    df = pd.concat([read("mip_baseline_weak"), read("mip_baseline_strong")], ignore_index=True)
    df["proven_optimal"] = df["proven_optimal"].fillna(False).astype(bool)
    main = df[df["config"].isin(CONFIG_NAME)]
    sizes = ["n50-factor", "n100-factor", "n200-factor", "n300-factor"]

    # Table: proven optimal and final gap, by formulation x algorithm x size.
    rows = []
    for cfg, label in CONFIG_NAME.items():
        row = {"Model and search": label}
        for cell in sizes:
            g = main[(main["config"] == cfg) & (main["cell"] == cell)]
            row[f"{cell}|opt"] = g["proven_optimal"].mean()
            row[f"{cell}|gap"] = g["gap_cplex"].median()
            row[f"{cell}|time"] = g["runtime"].median()
        rows.append(row)
    t = pd.DataFrame(rows)
    fm = {c: (pct if c.endswith("gap") else (lambda v: pct(v, 0)) if c.endswith("opt") else secs) for c in t.columns[1:]}
    header = ["Model and search"] + [h for _ in sizes for h in ("opt.", "gap", "time")]
    latex_table(t, TABLES / "mip_formulations", formats=fm, rules_before=(2, 4), header=header,
                groups=[("", 1)] + [(f"$N = {c[1:].split('-')[0]}$", 3) for c in sizes])

    # Table: perspective model across the six cells, both searches, with root gaps of all formulations.
    root = read("mip_root_gaps").groupby(["cell", "formulation"])["root_gap"].median().unstack()
    rows = []
    cells = sizes + ["n100-basic", "n100-full"]
    for cell in cells:
        row = {"Instances": "$N = " + cell[1:].replace("-", "$, ")}
        for f in ("bigm", "split", "perspective"):
            row[f"root {f}"] = root.loc[cell, f]
        for cfg in ("perspective-bb", "perspective-bc"):
            g = main[(main["config"] == cfg) & (main["cell"] == cell)]
            row[f"{cfg} time"] = g["runtime"].median()
            row[f"{cfg} nodes"] = g["nodes"].median()
        rows.append(row)
    t = pd.DataFrame(rows)
    fm = {c: (pct if c.startswith("root") else secs if c.endswith("time") else count) for c in t.columns[1:]}
    latex_table(t, TABLES / "mip_perspective", formats=fm, rules_before=(4,),
                header=["Instances", "big-M", "split", "persp.", "time", "nodes", "time", "nodes"],
                groups=[("", 1), ("root relaxation gap", 3), ("branch-and-bound", 2), ("branch-and-cut", 2)])  # fmt: skip

    # Table: reliability of the perspective model under different settings.
    names = {
        "perspective-bc": "QCP at every node, cone tol. $10^{-9}$ (used here)",
        "perspective-bc-cplexdefault": "CPLEX defaults",
        "perspective-bc-oa": "Outer approximation, cone tol. $10^{-9}$",
        "perspective-bc-gap1%": "Stop at 1% gap", "perspective-bc-gap5%": "Stop at 5% gap",
    }  # fmt: skip
    rows = []
    for cfg, label in names.items():
        g = df[df["config"] == cfg]
        rows.append({"Setting": label, "runs": len(g), "optimal status": g["proven_optimal"].mean(),
                     "false optimal": g["false_optimal"].fillna(False).astype(bool).mean(),
                     "mean gap": g["gap_to_ref"].mean(), "max gap": g["gap_to_ref"].max(),
                     "median time": g["runtime"].median(), "retries": int((g["retries"] > 0).sum())})  # fmt: skip
    t = pd.DataFrame(rows)
    latex_table(t, TABLES / "mip_reliability", rules_before=(3,),
                formats={"optimal status": lambda v: pct(v, 0), "false optimal": lambda v: pct(v, 0),
                         "mean gap": lambda v: pct(v, 3), "max gap": lambda v: pct(v, 2), "median time": secs},
                header=["Setting", "runs", "optimal status", "false optimal", "mean gap", "max gap", "median time", "retries"])  # fmt: skip
    NUMBERS["mip"] = {
        "formulations": {cfg: {cell: {"opt": float(main[(main.config == cfg) & (main.cell == cell)].proven_optimal.mean()),
                                      "gap": float(main[(main.config == cfg) & (main.cell == cell)].gap_cplex.median()),
                                      "time": float(main[(main.config == cfg) & (main.cell == cell)].runtime.median()),
                                      "nodes": float(main[(main.config == cfg) & (main.cell == cell)].nodes.median())}
                                for cell in cells} for cfg in CONFIG_NAME},
        "root_gap": {c: root.loc[c].to_dict() for c in cells},
        "reliability": t.set_index("Setting").to_dict("index"),
        "weak_incumbent_gap": main[main.formulation.isin(["bigm", "split"])].groupby("config")["gap_to_ref"].agg(["mean", "max"]).to_dict("index"),
    }  # fmt: skip
    if (RAW / "mip_emphasis.csv").exists():
        e = read("mip_emphasis").groupby("config").agg(time=("runtime", "median"), nodes=("nodes", "median"),
                                                       optimal=("proven_optimal", "mean"))  # fmt: skip
        NUMBERS["mip"]["emphasis"] = e.to_dict("index")

    # Figure: (a) gap at the time limit by formulation and size, (b) incumbent and bound over time on one instance.
    use_paper_style()
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.5), gridspec_kw={"width_ratios": [1.15, 1]})
    ax = axes[0]
    shades = {"bigm": "#9ec5f4", "split": "#5598e7", "perspective": "#184f95"}  # one hue, light -> dark = tighter model
    ns = [50, 100, 200, 300]
    for q, f in enumerate(("bigm", "split", "perspective")):
        vals = [main[(main.config == f"{f}-bc") & (main.cell == f"n{n}-factor")]["gap_cplex"].median() for n in ns]
        x = np.arange(4) + (q - 1) * 0.26
        v = np.array(vals) * 100
        ax.bar(x, np.where(v < 0.05, np.nan, v), width=0.24, color=shades[f],
               label={"bigm": "Big-M", "split": "Split", "perspective": "Perspective"}[f], edgecolor="white", linewidth=0.6)  # fmt: skip
        for xi, vi in zip(x, v):
            if vi < 0.05:  # solved to the stopping gap: no bar, a mark at the axis
                ax.plot([xi], [0.07], marker="v", color=shades[f], ms=4.5)
    ax.set_yscale("log")
    ax.set_ylim(0.05, 3000)
    ax.annotate("$\\blacktriangledown$ = solved (gap below 0.05%)", (0.98, 0.97), xycoords="axes fraction", va="top", ha="right",
                fontsize=7, color=MUTED)
    ax.set_xticks(range(4), [f"$N={n}$" for n in ns])
    ax.set_ylabel("median gap at stop (%)")
    ax.set_title("(a) Gap reached by branch-and-cut")
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.14), handlelength=1.2, columnspacing=1.2)
    ax.grid(axis="x", visible=False)

    ax = axes[1]
    traj = {**json.loads((RAW / "mip_trajectories_weak.json").read_text()),
            **json.loads((RAW / "mip_trajectories_strong.json").read_text())}  # fmt: skip
    cand = main[(main.cell == "n100-factor") & (main.config == "perspective-bc")].sort_values("runtime")
    inst = cand.iloc[len(cand) // 2]["instance"]
    ref = float(cand.iloc[len(cand) // 2]["objective_ref"])
    for f in ("bigm", "split", "perspective"):
        tr = traj.get(f"{f}-bc|{inst}", [])
        if not tr:
            continue
        limit = float(main[(main.config == f"{f}-bc") & (main.instance == inst)]["runtime"].iloc[0])
        ts = [p[0] for p in tr] + [limit]
        bound = [max(p[2], 1e-3) / ref for p in tr]
        ax.step(ts, bound + [bound[-1]], where="post", color=shades[f], lw=1.6)
        ax.annotate({"bigm": "Big-M", "split": "Split", "perspective": "Perspective"}[f], (ts[-1], bound[-1]),
                    xytext=(0, -4 if f == "perspective" else 4), textcoords="offset points", ha="right",
                    va="top" if f == "perspective" else "bottom", fontsize=7.5, color=MUTED)  # fmt: skip
    ax.axhline(1.0, color=MUTED, lw=0.8, ls=":")
    ax.annotate("optimum", (0.012, 1.0), xytext=(0, 3), textcoords="offset points", fontsize=7.5, color=MUTED)
    ax.set_xscale("log")
    ax.set_xlim(0.01, 40)
    ax.set_ylim(0, 1.12)
    ax.set_xlabel("seconds")
    ax.set_ylabel("lower bound / optimal value")
    ax.set_title("(b) Lower bound over time, one instance ($N=100$)")
    fig.tight_layout(w_pad=2.0)
    save(fig, FIGURES / "mip_baseline")


# --------------------------------------------------------------------------- #
# Experiments 1 and 2: accuracy and constraint satisfaction
# --------------------------------------------------------------------------- #
ACC_ROWS = [  # (method key in accuracy.csv, label, group)
    ("heuristic: top-K benchmark + QP", "Top-$K$ benchmark + QP", "heuristic"),
    ("heuristic: relaxation rounding + QP", "Relaxation rounding + QP", "heuristic"),
    ("mlp / raw", "MLP, raw output", "raw"),
    ("gnn_n100 / raw", "GNN (same data as MLP), raw", "raw"),
    ("gnn / raw", "GNN, raw output", "raw"),
    ("gnn_optlabel / raw", "GNN, single-optimum labels, raw", "raw"),
    ("gnn_relax / raw", "GNN-relax, raw output", "raw"),
    ("mlp / qp", "MLP + QP layer", "decoded"),
    ("gnn / project", "GNN + projection", "decoded"),
    ("gnn / qp", "GNN + QP layer", "decoded"),
    ("gnn / sample", "GNN + QP layer, 16 samples", "decoded"),
    ("gnn_relax / qp", "GNN-relax + QP layer", "decoded"),
    ("gnn_relax / sample", "GNN-relax + QP layer, 16 samples", "decoded"),
]


def _acc_table(df: pd.DataFrame, rows_spec: list) -> pd.DataFrame:
    rows = []
    for key, label, _ in rows_spec:
        g = df[df["method"] == key]
        if g.empty:
            continue
        gs = gap_stats(g)
        rows.append({"Method": label, "E_w": g["E_w"].mean(), "decision": g["decision_acc"].mean(),
                     "F1": g["support_f1"].mean(), "obj_diff": g["gap"].abs().median(),
                     "feasible": g["feasible"].astype(bool).mean(), "gap_mean": gs["gap_mean"], "gap_median": gs["gap_median"]})  # fmt: skip
    return pd.DataFrame(rows)


def accuracy() -> None:
    df = read("accuracy")
    df["feasible"] = df["feasible"].fillna(False).astype(bool)
    fm = {"E_w": lambda v: num(v, 3), "decision": pct, "F1": lambda v: num(v, 3), "obj_diff": pct,
          "feasible": pct, "gap_mean": lambda v: pct(v, 2), "gap_median": lambda v: pct(v, 2)}  # fmt: skip
    header = ["Method", "$E_w$", "decision acc.", "support F1", "|obj. diff.|", "feasible", "mean gap", "median gap"]
    t100 = _acc_table(df[df["n"] == 100], ACC_ROWS)
    breaks = tuple(i for i in range(1, len(t100)) if ACC_ROWS[[r[1] for r in ACC_ROWS].index(t100.Method[i])][2]
                   != ACC_ROWS[[r[1] for r in ACC_ROWS].index(t100.Method[i - 1])][2])  # fmt: skip
    latex_table(t100, TABLES / "accuracy_n100", formats=fm, header=header, rules_before=breaks)
    tall = _acc_table(df, [r for r in ACC_ROWS if not r[0].startswith(("mlp", "gnn_n100"))])
    latex_table(tall, TABLES / "accuracy_all", formats=fm, header=header)
    NUMBERS["accuracy_n100"] = t100.set_index("Method").to_dict("index")
    NUMBERS["accuracy_all"] = tall.set_index("Method").to_dict("index")
    NUMBERS["accuracy_counts"] = {"n100": int(df[df.n == 100]["instance"].nunique()), "all": int(df["instance"].nunique())}

    # Constraint satisfaction ladder (all test instances).
    ladder = [
        ("gnn / raw", "1. GNN, raw output"),
        ("gnn_penalty / raw", "2a. GNN, penalty training, raw"),
        ("gnn_lagrangian / raw", "2b. GNN, Lagrangian training, raw"),
        ("gnn / project", "3. GNN + projection"),
        ("gnn_lagrangian / project", "3. GNN (Lagrangian) + projection"),
        ("gnn / qp", "4. GNN + QP layer"),
        ("gnn / sample", "4. GNN + QP layer, 16 samples"),
    ]
    rows = []
    for key, label in ladder:
        g = df[df["method"] == key]
        if g.empty:
            continue
        row = {"Method": label, "budget": g["budget"].mean(), "bounds": g[["negative", "upper", "min_buy"]].max(axis=1).mean(),
               "link": g["link"].mean(), "band": g["band"].mean(), "turnover": g.loc[g.level == "full", "turnover"].mean(),
               "card": (g["cardinality"] > 0).mean(), "found": g["found"].astype(bool).mean()}  # fmt: skip
        for tol in TOLS:
            row[f"feas{tol:g}"] = feasible_at(g, tol).mean()
        rows.append(row)
    t = pd.DataFrame(rows)
    fmv = lambda v: "0" if (not pd.isna(v) and abs(v) < 5e-9) else sci(v)  # noqa: E731
    latex_table(t, TABLES / "feasibility",
                formats={"budget": fmv, "bounds": fmv, "link": fmv, "band": fmv, "turnover": fmv, "card": pct, "found": pct,
                         **{f"feas{tol:g}": pct for tol in TOLS}},
                header=["Method", "budget", "bounds", "linking", "bands", "turnover", "card. viol.", "returned",
                        "$10^{-5}$", "$10^{-3}$", "$10^{-2}$"], rules_before=(1, 3, 5),
                groups=[("", 1), ("mean residual", 5), ("", 2), ("feasible at tolerance", 3)])  # fmt: skip
    NUMBERS["feasibility"] = t.set_index("Method").to_dict("index")
    by_level = {}
    for key in ("gnn / raw", "gnn / project", "gnn / qp", "gnn / sample", "gnn_lagrangian / raw", "gnn_penalty / raw"):
        g = df[df["method"] == key]
        by_level[key] = {lvl: float(x["feasible"].mean()) for lvl, x in g.groupby("level")}
    NUMBERS["feasibility_by_level"] = by_level
    qp = df[df["method"] == "gnn / qp"]
    NUMBERS["admm"] = {"warm_median": float(qp["admm_iterations"].median()), "cold_median": float(qp["admm_iterations_cold"].median()),
                       "warm_mean": float(qp["admm_iterations"].mean()), "cold_mean": float(qp["admm_iterations_cold"].mean())}  # fmt: skip

    # Figure: how close each method gets to the optimum, and the largest constraint violation by decoder.
    use_paper_style()
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.9), gridspec_kw={"width_ratios": [1.25, 1]})
    ax = axes[0]
    show = [("heuristic: top-K benchmark + QP", "Top-$K$ benchmark + QP"),
            ("heuristic: relaxation rounding + QP", "Relaxation rounding + QP"),
            ("gnn / project", "GNN + projection"), ("gnn / qp", "GNN + QP layer"),
            ("gnn / sample", "GNN + QP layer (16 samples)"),
            ("gnn_relax / qp", "GNN-relax + QP layer"), ("gnn_relax / sample", "GNN-relax + QP layer (16 samples)")]  # fmt: skip
    bins = [("optimal", "#184f95"), ("within 1%", "#5598e7"), ("within 5%", "#9ec5f4"), ("worse than 5%", "#d6e6fa"),
            ("not feasible", "#cfcec9")]  # fmt: skip
    quality = {}
    for row, (key, label) in enumerate(show):
        g = df[df["method"] == key]
        f, gap = g["feasible"].astype(bool), g["gap"]
        shares = [(f & (gap <= 1e-4)).mean(), (f & (gap > 1e-4) & (gap <= 0.01)).mean(), (f & (gap > 0.01) & (gap <= 0.05)).mean(),
                  (f & (gap > 0.05)).mean(), (~f).mean()]  # fmt: skip
        quality[label] = dict(zip([b for b, _ in bins], map(float, shares)))
        left = 0.0
        for (name, color), share in zip(bins, shares):
            ax.barh(row, 100 * share, left=100 * left, height=0.62, color=color, edgecolor="white", linewidth=0.8,
                    label=name if row == 0 else None)  # fmt: skip
            if name == "optimal" and share > 0.08:
                ax.text(100 * left + 1.5, row, f"{100 * share:.0f}%", va="center", ha="left", fontsize=7, color="white")
            left += share
    NUMBERS["quality_shares"] = quality
    ax.set_yticks(range(len(show)), [lab for _, lab in show])
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("share of test instances (%)")
    ax.set_title("(a) Objective gap to the optimum")
    ax.grid(axis="y", visible=False)
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.32, -0.2), handlelength=1.0, columnspacing=1.0, fontsize=7.5)

    ax = axes[1]
    show = [("gnn / raw", "Raw"), ("gnn_penalty / raw", "Penalty"), ("gnn_lagrangian / raw", "Lagrangian"),
            ("gnn / project", "Projection"), ("gnn / qp", "QP layer")]  # fmt: skip
    data, labels = [], []
    for key, label in show:
        g = df[(df["method"] == key) & df["found"].astype(bool)]["max_violation"].clip(lower=1e-12)
        if len(g):
            data.append(g.values); labels.append(label)  # noqa: E702
    bp = ax.boxplot(data, vert=False, widths=0.55, patch_artist=True, showfliers=False, medianprops=dict(color="white", lw=1.4),
                    whiskerprops=dict(color=MUTED, lw=0.8), capprops=dict(color=MUTED, lw=0.8), whis=(5, 95))  # fmt: skip
    for patch in bp["boxes"]:
        patch.set(facecolor=FAMILY["nn"]["color"], edgecolor="none")
    ax.axvline(1e-5, color=MUTED, lw=0.8, ls=":")
    ax.annotate("tolerance", (1e-5, 0.45), xytext=(3, 0), textcoords="offset points", fontsize=7.5, color=MUTED, va="top")
    ax.set_yticks(range(1, len(labels) + 1), labels)
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set_xlabel("largest constraint violation")
    ax.set_title("(b) Constraint violation (GNN)")
    ax.grid(axis="y", visible=False)
    fig.tight_layout(w_pad=1.0)
    save(fig, FIGURES / "accuracy")


# --------------------------------------------------------------------------- #
# Section 3.3: hybrids
# --------------------------------------------------------------------------- #
def _hyb_row(g: pd.DataFrame, base: pd.DataFrame, label: str) -> dict:
    m = g.merge(base[["instance", "t_total"]], on="instance", suffixes=("", "_cplex"))
    feas = g["feasible"].fillna(False).astype(bool)
    return {"Method": label, "returned": g["found"].astype(bool).mean(), "optimal": (feas & (g["gap"] <= 1e-4)).mean(),
            "gap_mean": g.loc[feas, "gap"].mean(), "gap_max": g.loc[feas, "gap"].max(),
            "time": g["t_total"].median(), "time_mean": g["t_total"].mean(),
            "speedup": (m["t_total_cplex"] / m["t_total"]).median()}  # fmt: skip


def hybrid() -> None:
    df = read("hybrid")
    df["feasible"] = df["feasible"].fillna(False).astype(bool)
    fm = {"returned": pct, "optimal": pct, "gap_mean": lambda v: pct(v, 2), "gap_max": lambda v: pct(v, 1), "time": secs,
          "time_mean": secs, "speedup": lambda v: "--" if pd.isna(v) else f"{v:.1f}$\\times$"}  # fmt: skip
    header = ["Method", "returned", "optimal", "mean gap", "max gap", "median time", "mean time", "speed-up"]
    out = {}
    for ds, tag in (("test (N=100)", "synthetic"), ("real_test", "real")):
        d = df[df["dataset"] == ds]
        base = d[d["method"] == "cplex"]
        spec = [("cplex", "CPLEX (0.01% gap)"), ("cplex (1% gap)", "CPLEX (1% gap)")]
        spec += [(f"fix {c}%", f"Fix-and-solve, coverage {c}%") for c in (30, 50, 70, 90)]
        spec += [("fix 100%", "Fix all (QP only)")]
        spec += [(f"search k0=0.9 k1=0.5 D={dl}", f"Trust region, $\\Delta = {dl}$") for dl in (0, 2, 8)]
        spec += [("mip start", "MIP start"), ("mip start (1% gap)", "MIP start (1% gap)"), ("learned dive", "Learned dive")]
        spec += [(f"cascade {c}%", f"Cascade, accept below {c}%") for c in (2, 5, 10)]
        rows = [_hyb_row(d[d["method"] == key], base, label) for key, label in spec if (d["method"] == key).any()]
        t = pd.DataFrame(rows)
        latex_table(t, TABLES / f"hybrid_{tag}", formats=fm, header=header, rules_before=(2, 7, 10, 13))
        out[tag] = t.set_index("Method").to_dict("index")
        casc = d[d["group"] == "cascade"]
        out[f"{tag}_accept_rate"] = {str(k): float((g["path"] == "accept").mean()) for k, g in casc.groupby("threshold")}
        out[f"{tag}_n"] = int(base["instance"].nunique())
        # Trust-region grid: every (k0, k1, Delta).
        s = d[d["group"] == "search"]
        grid = s.groupby(["r0", "r1", "delta"]).apply(
            lambda g: pd.Series({"returned": g["found"].astype(bool).mean(), "gap": g.loc[g.feasible, "gap"].mean(),
                                 "optimal": (g.feasible & (g.gap <= 1e-4)).mean(), "time": g["t_total"].median()})).reset_index()  # fmt: skip
        out[f"{tag}_search_grid"] = grid.to_dict("records")
        if tag == "synthetic":
            g2 = grid.copy()
            g2["Sets"] = g2.apply(lambda r: f"$k_0 = {r.r0:.1f}(N-K)$, $k_1 = {r.r1:.1f}K$", axis=1)
            g2 = g2[["Sets", "delta", "returned", "optimal", "gap", "time"]]
            latex_table(g2, TABLES / "search_grid", formats={"delta": count, "returned": pct, "optimal": pct,
                                                                  "gap": lambda v: pct(v, 2), "time": secs},
                        header=["Fixed sets", "$\\Delta$", "returned", "optimal", "mean gap", "median time"], rules_before=(5, 10))  # fmt: skip
    NUMBERS["hybrid"] = out

    fl = read("hybrid_flip")
    fl["feasible"] = fl["feasible"].fillna(False).astype(bool)
    rows = []
    for (ds, m, method), g in fl.groupby(["dataset", "flipped", "method"]):
        rows.append({"dataset": ds, "flipped": int(m), "method": method, "infeasible": 1 - g["found"].astype(bool).mean(),
                     "gap": g.loc[g.feasible, "gap"].mean(), "time": g["t_total"].median()})  # fmt: skip
    f = pd.DataFrame(rows)
    piv = f[f.dataset == "test (N=100)"].pivot(index="flipped", columns="method", values=["infeasible", "gap"])
    order = ["fix all", "fix 90%", "trust region D=2m"]
    t = pd.DataFrame({"Inclusions corrupted": piv.index})
    for m in order:
        t[f"{m}|inf"] = piv[("infeasible", m)].values
        t[f"{m}|gap"] = piv[("gap", m)].values
    latex_table(t, TABLES / "flip", formats={c: (pct if c.endswith("inf") else (lambda v: pct(v, 2))) for c in t.columns[1:]},
                header=["Inclusions corrupted"] + ["infeasible", "mean gap"] * 3,
                groups=[("", 1), ("fix all", 2), ("fix 90%", 2), ("trust region, $\\Delta = 2m$", 2)])  # fmt: skip
    NUMBERS["flip"] = f.to_dict("records")

    # Figure: coverage sweep and the time / quality frontier of all hybrids.
    use_paper_style()
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.6))
    d = df[df["dataset"] == "test (N=100)"]
    base_t = d[d["method"] == "cplex"]["t_total"].median()
    ax = axes[0]
    cov = d[d["group"] == "coverage"].groupby("coverage").apply(
        lambda g: pd.Series({"time": g["t_total"].median(), "gap": g.loc[g.feasible, "gap"].mean(),
                             "opt": (g.feasible & (g.gap <= 1e-4)).mean()}))  # fmt: skip
    ax.plot(cov.index * 100, cov["time"], color=FAMILY["hybrid"]["color"], marker="^", ls="-")
    ax.axhline(base_t, color=FAMILY["mip"]["color"], lw=1.2)
    ax.annotate("CPLEX alone", (104, base_t), xytext=(0, 3), textcoords="offset points", ha="right", fontsize=7.5, color=MUTED)
    for c, row in cov.iterrows():
        last = c >= 0.999
        ax.annotate(f"{100 * row['opt']:.0f}% optimal", (100 * c, row["time"]), xytext=(-7, 0) if last else (5, 4),
                    textcoords="offset points", ha="right" if last else "left", va="center" if last else "bottom",
                    fontsize=7, color=MUTED)  # fmt: skip
    ax.set_yscale("log")
    ax.set_xlabel("coverage: share of binaries fixed (%)")
    ax.set_ylabel("median time (s)")
    ax.set_title("(a) Fix-and-solve coverage sweep")
    ax.set_xlim(15, 106)

    ax = axes[1]
    pts = [("cplex", "CPLEX, MIP start,\ntrust region", "mip", (0, -10)), ("cplex (1% gap)", "CPLEX 1%", "mip", (5, -3)),
           ("fix 50%", "fix 50%", "hybrid", (0, 6)), ("fix 70%", "fix 70%", "hybrid", (-5, -3)),
           ("fix 90%", "fix 90%", "hybrid", (-5, 0)), ("fix 100%", "fix all", "hybrid", (5, 0)),
           ("search k0=0.9 k1=0.5 D=2", None, "hybrid", None), ("mip start", None, "hybrid", None),
           ("learned dive", "dive", "hybrid", (5, 0)), ("cascade 5%", "cascade 5%", "hybrid", (5, 0))]  # fmt: skip
    for key, label, fam, off in pts:
        g = d[d["method"] == key]
        if g.empty:
            continue
        x, y = g["t_total"].median(), 100 * (g.feasible & (g.gap <= 1e-4)).mean()
        ax.scatter([x], [y], s=26, color=FAMILY[fam]["color"], marker=FAMILY[fam]["marker"], zorder=3, edgecolor="white", linewidth=0.6)
        if label is None:
            continue
        ax.annotate(label, (x, y), xytext=off, textcoords="offset points", fontsize=7, color=MUTED, linespacing=0.95,
                    ha="left" if off[0] > 0 else "right" if off[0] < 0 else "center",
                    va="top" if off[1] < -5 else "bottom" if off[1] > 5 else "center")  # fmt: skip
    ax.set_xscale("log")
    ax.set_ylim(0, 112)
    ax.set_xlabel("median time (s)")
    ax.set_ylabel("optimal portfolio returned (%)")
    ax.set_title("(b) Time against quality")
    fig.tight_layout(w_pad=1.5)
    save(fig, FIGURES / "hybrid")


# --------------------------------------------------------------------------- #
# Experiment 3: conditioning and sensitivity
# --------------------------------------------------------------------------- #
def sensitivity() -> None:
    s, c = read("sensitivity"), read("conditioning")
    methods = [("cplex", "CPLEX (exact)"), ("gnn + qp layer", "GNN + QP layer"), ("gnn + search", "GNN + trust region")]
    ok = s[s["found_base"].astype(bool) & s["found_pert"].astype(bool) & s["perturbed_feasible"].astype(bool)]

    rows = []
    for kind in ("exposures", "covariance", "targets"):
        for eps in sorted(ok["eps"].unique()):
            row = {"Perturbed input": kind, "size": f"{100 * eps:.0f}%"}
            for key, _ in methods:
                g = ok[(ok.kind == kind) & (ok.eps == eps) & (ok.method == key)]
                row[f"{key}|dw"] = g["delta_w"].median()
                row[f"{key}|names"] = g["names_changed"].mean()
            g = s[(s.kind == kind) & (s.eps == eps) & (s.method == "cplex")]
            row["mismatch"] = g["mismatch"].median()
            row["still"] = g["old_still_feasible"].astype(bool).mean()
            rows.append(row)
    t = pd.DataFrame(rows)
    fm = {col: (lambda v: num(v, 3)) if col.endswith("dw") else (lambda v: num(v, 2)) for col in t.columns[2:]}
    fm |= {"mismatch": lambda v: num(v, 3), "still": pct}
    latex_table(t, TABLES / "sensitivity", formats=fm, rules_before=(2, 4), align="lr" + "r" * 8,
                header=["Perturbed input", "size", "$S$", "names", "$S$", "names", "$S$", "names", "mismatch", "still feasible"],
                groups=[("", 2), ("CPLEX", 2), ("GNN + QP layer", 2), ("GNN + trust region", 2), ("old optimum", 2)])  # fmt: skip

    # Conditioning ladders (paired instances; 5% perturbations, by kind of input).
    rows = []
    kinds = ("exposures", "covariance", "targets")
    for ladder, title in (("loading_corr", "loading correlation"), ("factor_cond", "factor eigenvalue ratio")):
        for value in sorted(c[c.ladder == ladder]["value"].unique()):
            cc = c[(c.ladder == ladder) & (c.value == value)]
            row = {"Ladder": title, "value": f"{value:g}", "feasible": len(cc) / cc["generated_in_cell"].iloc[0],
                   "cond_B": cc["cond_B"].median(), "cond_Sigma_f": cc["cond_Sigma_f"].median(),
                   "cond_KKT": cc["cond_KKT"].median(), "jac": cc["jac_targets"].median()}  # fmt: skip
            for kind in kinds:
                for key in ("cplex", "gnn + qp layer"):
                    g = ok[(ok.ladder == ladder) & (ok.value == value) & (ok.method == key) & (ok.eps == 0.05) & (ok.kind == kind)]
                    row[f"{kind}|{key}"] = g["delta_w"].median()
            g = s[(s.ladder == ladder) & (s.value == value) & (s.method == "gnn + qp layer")]
            row["nn_gap"] = g["gap_base"].mean()
            rows.append(row)
    t2 = pd.DataFrame(rows)
    latex_table(t2, TABLES / "conditioning", rules_before=(4,), align="lr" + "r" * 12,
                formats={"feasible": lambda v: pct(v, 0), "cond_B": lambda v: num(v, 1), "cond_Sigma_f": count, "cond_KKT": count,
                         "jac": lambda v: num(v, 2), "nn_gap": lambda v: pct(v, 1),
                         **{f"{k}|{m}": (lambda v: num(v, 3)) for k in kinds for m in ("cplex", "gnn + qp layer")}},
                header=["Ladder", "value", "feasible", "$\\kappa(B)$", "$\\kappa(\\Sigma_f)$", "$\\kappa$(KKT)", "$\\|J\\|$",
                        "exact", "GNN", "exact", "GNN", "exact", "GNN", "GNN gap"],
                groups=[("", 3), ("conditioning", 4), ("$S$, exposures", 2), ("$S$, covariance", 2), ("$S$, targets", 2), ("", 1)])  # fmt: skip

    # Decomposition: how much of the network's movement is inherited from the problem?
    wide = ok.pivot_table(index=["instance", "kind", "eps"], columns="method", values="delta_w").dropna()
    corr = {m: float(np.corrcoef(np.log(wide["cplex"] + 1e-6), np.log(wide[m] + 1e-6))[0, 1]) for m in ("gnn + qp layer", "gnn + search")}
    excess = {m: float((wide[m] - wide["cplex"]).median()) for m in ("gnn + qp layer", "gnn + search")}
    ratio = {m: float((wide[m] / wide["cplex"].clip(lower=1e-6)).median()) for m in ("gnn + qp layer", "gnn + search")}
    raw = s[s.method == "gnn raw outputs"]
    kc = c.merge(ok[(ok.method == "cplex") & (ok.eps == 0.05)].groupby("instance")["delta_w"].median().rename("S"), on="instance")
    NUMBERS["sensitivity"] = {
        "table": t.to_dict("records"), "conditioning": t2.to_dict("records"), "corr_log_S_with_cplex": corr,
        "median_excess_S": excess, "median_ratio_S": ratio,
        "raw_delta_p_median": float(raw["delta_p"].median()), "raw_names_changed_mean": float(raw["names_changed"].mean()),
        "raw_delta_w_median": float(raw["delta_w"].median()),
        "rank_corr_S_condKKT": float(kc[["S", "cond_KKT"]].corr(method="spearman").iloc[0, 1]),
        "rank_corr_S_jac": float(kc[["S", "jac_targets"]].corr(method="spearman").iloc[0, 1]),
        "rank_corr_S_condB": float(kc[["S", "cond_B"]].corr(method="spearman").iloc[0, 1]),
        "rank_corr_by_kind": {
            kind: {col: float(c.merge(ok[(ok.method == "cplex") & (ok.eps == 0.05) & (ok.kind == kind)][["instance", "delta_w"]],
                                      on="instance")[["delta_w", col]].corr(method="spearman").iloc[0, 1])
                   for col in ("jac_targets", "cond_KKT", "cond_B", "cond_Sigma_f", "cond_Sigma_SS")}
            for kind in ("exposures", "covariance", "targets")},
        "feasible_pert": {k: float(g["feasible_pert"].astype(bool).mean()) for k, g in ok[ok.method != "cplex"].groupby("method")},
        "gap_pert": {k: float(g["gap_pert"].mean()) for k, g in ok.groupby("method")},
        "gap_base": {k: float(g["gap_base"].mean()) for k, g in ok.groupby("method")},
        "pert_infeasible_rate": float(1 - s[s.method == "cplex"]["perturbed_feasible"].astype(bool).mean()),
        "found_pert": {k: float(g["found_pert"].astype(bool).mean()) for k, g in s[s.perturbed_feasible.astype(bool)].groupby("method")},
    }

    use_paper_style()
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.45))
    fams = {"cplex": "mip", "gnn + qp layer": "nn", "gnn + search": "hybrid"}
    for ax, ladder, xl, ttl in ((axes[0], "loading_corr", "loading correlation", "(a) Exposures perturbed"),
                                (axes[1], "factor_cond", "factor eigenvalue ratio", "(b) Covariance perturbed")):  # fmt: skip
        vals = sorted(c[c.ladder == ladder]["value"].unique())
        for key, label in methods:
            kind = "exposures" if ladder == "loading_corr" else "covariance"
            y = [ok[(ok.ladder == ladder) & (ok.value == v) & (ok.method == key) & (ok.eps == 0.05) & (ok.kind == kind)]["delta_w"].median()
                 for v in vals]  # fmt: skip
            st = FAMILY[fams[key]]
            ax.plot(range(len(vals)), y, color=st["color"], ls=st["ls"], marker=st["marker"], label=label)
        ax.set_xticks(range(len(vals)), [f"{v:g}" for v in vals])
        ax.set_xlabel(xl)
        ax.set_title(ttl)
        ax.set_ylim(bottom=0)
    axes[0].set_ylabel("median change in weights $S$")
    handles, labels_ = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels_, ncol=3, loc="lower left", bbox_to_anchor=(0.06, -0.09), handlelength=2.4)
    ax = axes[2]
    lim = [3e-3, 3.0]
    ax.plot(lim, lim, color=MUTED, lw=0.8, ls=":")
    ax.scatter(wide["cplex"].clip(lower=lim[0]), wide["gnn + qp layer"].clip(lower=lim[0]), s=5, color=FAMILY["nn"]["color"],
               alpha=0.35, linewidth=0, rasterized=True)  # fmt: skip
    ax.set_xscale("log"); ax.set_yscale("log")  # noqa: E702
    ax.set_xlim(lim); ax.set_ylim(lim)  # noqa: E702
    ax.set_xlabel("$S$ of the exact optimum")
    ax.set_ylabel("$S$ of GNN + QP layer")
    ax.set_title("(c) Network against problem")
    fig.tight_layout(w_pad=1.2)
    save(fig, FIGURES / "sensitivity")


# --------------------------------------------------------------------------- #
# Experiment 4: run time and generalization
# --------------------------------------------------------------------------- #
RT_METHODS = [  # (key, label, family)
    ("cplex (0.01% gap)", "CPLEX, 0.01% gap", "mip"),
    ("cplex (1% gap)", "CPLEX, 1% gap", "mip"),
    ("cplex (5% gap)", "CPLEX, 5% gap", "mip"),
    ("top-K benchmark + QP", "Top-$K$ benchmark + QP", "heuristic"),
    ("relaxation rounding + QP", "Relaxation rounding + QP", "heuristic"),
    ("mlp + qp layer", "MLP + QP layer", "nn"),
    ("gnn + projection", "GNN + projection", "nn"),
    ("gnn + qp layer", "GNN + QP layer", "nn"),
    ("gnn + qp layer (16 samples)", "GNN + QP layer, 16 samples", "nn"),
    ("gnn-relax + qp layer", "GNN-relax + QP layer", "nn"),
    ("gnn-relax + qp layer (16 samples)", "GNN-relax + QP layer, 16 samples", "nn"),
    ("gnn + cplex qp", "GNN + CPLEX QP", "hybrid"),
    ("gnn + fix 70%", "GNN + fix 70%", "hybrid"),
    ("gnn + fix 50%", "GNN + fix 50%", "hybrid"),
    ("gnn-relax + fix 70%", "GNN-relax + fix 70%", "hybrid"),
    ("gnn + search", "GNN + trust region", "hybrid"),
    ("gnn + mip start", "GNN + MIP start", "hybrid"),
    ("gnn + cascade", "GNN + cascade (5%)", "hybrid"),
]


def _rt_summary(g: pd.DataFrame) -> dict:
    feas = g["feasible"].fillna(False).astype(bool)
    return {"feasible": feas.mean(), "gap": g.loc[feas, "gap"].mean(), "gap_med": g.loc[feas, "gap"].median(),
            "within1": (feas & (g["gap"] <= 0.01)).mean(), "time": g["seconds"].median(), "time_mean": g["seconds"].mean()}  # fmt: skip


def runtime() -> None:
    df = read("runtime")
    df["feasible"] = df["feasible"].fillna(False).astype(bool)
    fm = {"feasible": pct, "gap": lambda v: pct(v, 2), "within1": pct, "time": secs}
    out = {}

    # Table A: in-distribution test set, all methods.
    d = df[df.dataset == "test"]
    rows = [{"Method": label, **{k: v for k, v in _rt_summary(d[d.method == key]).items() if k in fm}}
            for key, label, _ in RT_METHODS if (d.method == key).any()]  # fmt: skip
    t = pd.DataFrame(rows)
    fams = [f for key, _, f in RT_METHODS if (d.method == key).any()]
    breaks = tuple(i for i in range(1, len(fams)) if fams[i] != fams[i - 1])
    latex_table(t, TABLES / "runtime_test", formats=fm, rules_before=breaks,
                header=["Method", "feasible", "mean gap", "within 1%", "median time"])  # fmt: skip
    out["test"] = t.set_index("Method").to_dict("index")
    out["test_n"] = int(d["instance"].nunique())

    # Table B: median time by size and by constraint level.
    keys = ["cplex (0.01% gap)", "cplex (1% gap)", "relaxation rounding + QP", "gnn + qp layer", "gnn-relax + qp layer",
            "gnn + fix 70%", "gnn-relax + fix 70%", "gnn + search", "gnn + cascade"]  # fmt: skip
    label_of = {k: lab for k, lab, _ in RT_METHODS}
    cols = [("N = 50", df[(df.dataset == "test") & (df.n == 50)]), ("N = 100", df[(df.dataset == "test") & (df.n == 100)]),
            ("N = 200", df[df.dataset == "test_n200"]), ("N = 300", df[df.dataset == "test_n300"])]  # fmt: skip
    lv = [(f"{l}", df[(df.dataset == "test") & (df.n == 100) & (df.level == l)]) for l in ("basic", "factor", "full")]
    rows = []
    for key in keys:
        row = {"Method": label_of[key]}
        for name, g in cols + lv:
            row[name] = g[g.method == key]["seconds"].median()
        rows.append(row)
    t = pd.DataFrame(rows)
    latex_table(t, TABLES / "runtime_scaling", formats={c: secs for c in t.columns[1:]}, rules_before=(2, 3, 5),
                header=["Method", "$N = 50$", "$N = 100$", "$N = 200$", "$N = 300$", "basic", "factor", "full"],
                groups=[("", 1), ("universe size (factor level)", 4), ("constraint level ($N = 100$)", 3)])  # fmt: skip
    out["scaling"] = t.set_index("Method").to_dict("index")

    # Table C: generalization - feasible share and mean gap by dataset.
    gkeys = ["relaxation rounding + QP", "mlp + qp layer", "gnn + qp layer", "gnn + qp layer (16 samples)", "gnn-relax + qp layer (16 samples)",
             "gnn + fix 70%", "gnn-relax + fix 70%", "gnn + search"]  # fmt: skip
    sets = [("test", "in-dist."), ("test_n200", "$N = 200$"), ("test_n300", "$N = 300$"), ("ood_collinear", "collinear"),
            ("ood_cardinality", "large $K$"), ("ood_regime", "regime")]  # fmt: skip
    rows = []
    for key in gkeys:
        row = {"Method": label_of[key]}
        for ds, _ in sets:
            sm = _rt_summary(df[(df.dataset == ds) & (df.method == key)])
            row[f"{ds}|f"], row[f"{ds}|g"] = sm["feasible"], sm["gap"]
        rows.append(row)
    t = pd.DataFrame(rows)
    latex_table(t, TABLES / "generalization", rules_before=(1, 5),
                formats={c: ((lambda v: pct(v, 0)) if c.endswith("|f") else (lambda v: pct(v, 2))) for c in t.columns[1:]},
                header=["Method"] + ["feas.", "gap"] * len(sets), groups=[("", 1)] + [(lab, 2) for _, lab in sets])  # fmt: skip
    out["generalization"] = {key: {ds: _rt_summary(df[(df.dataset == ds) & (df.method == key)]) for ds, _ in sets + [("real_test", "")]}
                             for key in df.method.unique()}  # fmt: skip
    out["set_sizes"] = {ds: int(df[df.dataset == ds]["instance"].nunique()) for ds in df.dataset.unique()}

    # Table D: real data - synthetic-only against fine-tuned networks.
    d = df[df.dataset == "real_test"]
    spec = [("cplex (0.01% gap)", "CPLEX, 0.01% gap"), ("cplex (1% gap)", "CPLEX, 1% gap"),
            ("top-K benchmark + QP", "Top-$K$ benchmark + QP"), ("relaxation rounding + QP", "Relaxation rounding + QP"),
            ("gnn + qp layer", "GNN (synthetic only) + QP layer"), ("gnn + qp layer (16 samples)", "GNN (synthetic only) + QP layer, 16 samples"),
            ("gnn (real) + qp layer", "GNN (fine-tuned) + QP layer"), ("gnn (real) + qp layer (16 samples)", "GNN (fine-tuned) + QP layer, 16 samples"),
            ("gnn-relax + qp layer (16 samples)", "GNN-relax (synthetic only) + QP layer, 16 samples"),
            ("gnn + fix 70%", "GNN (synthetic only) + fix 70%"), ("gnn (real) + fix 70%", "GNN (fine-tuned) + fix 70%"),
            ("gnn (real) + fix 50%", "GNN (fine-tuned) + fix 50%"), ("gnn (real) + search", "GNN (fine-tuned) + trust region"),
            ("gnn (real) + cascade", "GNN (fine-tuned) + cascade (5%)")]  # fmt: skip
    rows = [{"Method": label, **{k: v for k, v in _rt_summary(d[d.method == key]).items() if k in fm}}
            for key, label in spec if (d.method == key).any()]  # fmt: skip
    t = pd.DataFrame(rows)
    latex_table(t, TABLES / "runtime_real", formats=fm, rules_before=(2, 4, 9),
                header=["Method", "feasible", "mean gap", "within 1%", "median time"])  # fmt: skip
    out["real"] = t.set_index("Method").to_dict("index")
    out["cascade_accept"] = {ds: float((g["path"] == "accept").mean()) for ds, g in df[df.method.str.endswith("cascade")].groupby("dataset")}
    out["admm_iterations"] = float(df[df.method == "gnn + qp layer"]["admm_iterations"].median())
    out["cplex_retries"] = int((df[df.method == "cplex (0.01% gap)"]["retries"] > 0).sum())
    out["cplex_proven"] = float(df[df.method == "cplex (0.01% gap)"]["proven_optimal"].astype(bool).mean())
    NUMBERS["runtime"] = out

    # Figure: time against universe size; quality against time on the in-distribution set.
    use_paper_style()
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.75))
    ax = axes[0]
    lines = [("cplex (0.01% gap)", "CPLEX", "mip"), ("gnn + fix 70%", "GNN + fix 70%", "hybrid"),
             ("relaxation rounding + QP", "Relaxation rounding", "heuristic"), ("gnn + qp layer", "GNN + QP layer", "nn")]  # fmt: skip
    ns = [50, 100, 200, 300]
    for key, label, fam in lines:
        y = [g[g.method == key]["seconds"].median() for _, g in cols]
        st = FAMILY[fam]
        ax.plot(ns, y, color=st["color"], ls=st["ls"], marker=st["marker"])
        ax.annotate(label, (ns[-1], y[-1]), xytext=(5, 0), textcoords="offset points", va="center", fontsize=7.5, color=MUTED)
    ax.set_yscale("log")
    ax.set_xticks(ns)
    ax.set_xlim(35, 420)
    ax.set_xlabel("number of assets $N$")
    ax.set_ylabel("median time (s)")
    ax.set_title("(a) Run time against universe size")

    ax = axes[1]
    d = df[df.dataset == "test"]
    labels = {"cplex (0.01% gap)": ("CPLEX", (0, 7)), "cplex (5% gap)": ("CPLEX 5%", (0, -9)),
              "top-K benchmark + QP": ("top-$K$", (0, 7)), "relaxation rounding + QP": ("relax. rounding", (6, -2)),
              "mlp + qp layer": ("MLP + QP", (6, 4)), "gnn + projection": ("GNN + proj.", (0, -9)),
              "gnn + qp layer": ("GNN + QP", (6, 0)), "gnn + qp layer (16 samples)": ("GNN + QP (16)", (-6, 0)),
              "gnn-relax + qp layer (16 samples)": ("GNN-relax + QP (16)", (-6, 3)), "gnn + fix 70%": ("GNN + fix 70%", (-6, -2)),
              "gnn + cascade": ("cascade", (6, -2))}  # fmt: skip
    for key, label, fam in RT_METHODS:
        g = d[d.method == key]
        if g.empty or key in ("gnn + cplex qp",):
            continue
        sm = _rt_summary(g)
        st = FAMILY[fam]
        x, y = sm["time"], 100 * sm["within1"]
        ax.scatter([x], [y], s=26, color=st["color"], marker=st["marker"], zorder=3, edgecolor="white", linewidth=0.6)
        if key in labels:
            text, off = labels[key]
            ax.annotate(text, (x, y), xytext=off, textcoords="offset points", fontsize=6.8, color=MUTED,
                        ha="left" if off[0] > 0 else "right" if off[0] < 0 else "center",
                        va="top" if off[1] < -5 else "bottom" if off[1] > 5 else "center")  # fmt: skip
    handles = [plt.Line2D([], [], color=FAMILY[f]["color"], marker=FAMILY[f]["marker"], ls="", label=lab)
               for f, lab in (("mip", "MIP (CPLEX)"), ("heuristic", "heuristic"), ("nn", "network only"), ("hybrid", "hybrid"))]  # fmt: skip
    ax.legend(handles=handles, loc="lower right", handletextpad=0.2, fontsize=7.5)
    ax.set_xscale("log")
    ax.set_ylim(-14, 112)
    ax.set_xlabel("median time (s)")
    ax.set_ylabel("feasible and within 1% of optimum (%)")
    ax.set_title("(b) Time against quality, in-distribution")
    fig.tight_layout(w_pad=1.5)
    save(fig, FIGURES / "runtime")


# --------------------------------------------------------------------------- #
# Experiment 5: backtest
# --------------------------------------------------------------------------- #
def backtest() -> None:
    summ, dates, rets = read("backtest_summary"), read("backtest_dates"), read("backtest_returns")
    short = {
        "CPLEX (MIP)": "CPLEX (MIP)", "GNN + trust-region search (hybrid)": "GNN + trust region (hybrid)",
        "GNN + QP layer (NN only)": "GNN + QP layer", "GNN synthetic-only + QP layer (NN only)": "GNN (synthetic only) + QP layer",
        "GNN + projection (NN only)": "GNN + projection", "Top-K benchmark + QP (heuristic)": "Top-$K$ benchmark + QP",
    }  # fmt: skip
    rows = []
    for setup in ("factor", "full"):
        for name, label in short.items():
            s = summ[(summ.setup == setup) & (summ.Portfolio == name)]
            d = dates[(dates.setup == setup) & (dates.method == name)]
            if s.empty:
                continue
            s = s.iloc[0]
            rows.append({"Set-up": setup, "Method": label, "feasible": d["feasible"].astype(bool).mean(),
                         "te_ex": d["te_ex_ante"].mean(), "gap": d["gap_to_cplex"].mean() if setup == "factor" else np.nan,
                         "te_real": s["Tracking_Error"], "active": s["Active_Return"], "ir": s["Info_Ratio"],
                         "turnover": s["Ann_Turnover"], "time": d["seconds"].median()})  # fmt: skip
    t = pd.DataFrame(rows)
    latex_table(t, TABLES / "backtest", rules_before=(len(t[t["Set-up"] == "factor"]),), align="ll" + "r" * 8,
                formats={"feasible": lambda v: pct(v, 0), "te_ex": lambda v: f"{v:.2f}%", "gap": lambda v: pct(v, 2),
                         "te_real": lambda v: pct(v, 2), "active": lambda v: pct(v, 2), "ir": lambda v: num(v, 2),
                         "turnover": lambda v: f"{v:.1f}$\\times$", "time": secs},
                header=["Set-up", "Method", "feasible dates", "ex-ante TE", "gap to CPLEX", "realized TE", "active return",
                        "info. ratio", "turnover / yr", "median time"])  # fmt: skip
    bench = summ[summ.setup == "benchmark"].iloc[0]
    NUMBERS["backtest"] = {
        "table": t.to_dict("records"), "n_dates": int(dates["date"].nunique()), "first": dates["date"].min(), "last": dates["date"].max(),
        "benchmark": {"ann_return": float(bench["Ann_Return"]), "ann_vol": float(bench["Ann_Volatility"]), "sharpe": float(bench["Sharpe"])},
        "days": int(len(rets)),
    }  # fmt: skip

    use_paper_style()
    rets["Date"] = pd.to_datetime(rets["Date"])
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.6))
    show = [("CPLEX (MIP)", "CPLEX", "mip"), ("GNN + QP layer (NN only)", "GNN + QP layer", "nn"),
            ("GNN + trust-region search (hybrid)", "GNN + trust region", "hybrid"),
            ("Top-K benchmark + QP (heuristic)", "Top-$K$ benchmark", "heuristic")]  # fmt: skip
    b = rets["Nasdaq-100 (benchmark)"].fillna(0.0)
    ax = axes[0]
    for name, label, fam in show:
        col = f"factor|{name}"
        if col not in rets:
            continue
        active = (rets[col].fillna(0.0) - b).cumsum() * 100
        st = FAMILY[fam]
        ax.plot(rets["Date"], active, color=st["color"], ls=st["ls"], lw=1.3, label=label)
    ax.axhline(0, color=MUTED, lw=0.6)
    ax.set_ylabel("cumulative active return (%)")
    ax.set_title("(a) Tracking difference to the Nasdaq-100")
    ax.legend(loc="upper left", fontsize=7.5)
    for lab in ax.get_xticklabels():
        lab.set_rotation(30); lab.set_ha("right")  # noqa: E702

    ax = axes[1]
    d = dates[(dates.setup == "factor")]
    for name, label, fam in show:
        g = d[d.method == name].copy()
        g["date"] = pd.to_datetime(g["date"])
        st = FAMILY[fam]
        ax.plot(g["date"], g["te_ex_ante"], color=st["color"], ls=st["ls"], lw=1.3)
    ax.set_ylabel("ex-ante tracking error (%)")
    ax.set_title("(b) Optimized objective on each rebalance date")
    for lab in ax.get_xticklabels():
        lab.set_rotation(30); lab.set_ha("right")  # noqa: E702
    fig.tight_layout(w_pad=1.5)
    save(fig, FIGURES / "backtest")


# --------------------------------------------------------------------------- #
# Follow-up: GNN + QP layer, certificate, fix-and-solve repair
# --------------------------------------------------------------------------- #
PIPE_METHODS = [
    ("cplex (0.01% gap)", "CPLEX, 0.01% gap"), ("cplex (1% gap)", "CPLEX, 1% gap"),
    ("gnn + qp layer", "GNN + QP layer"), ("gnn + fix 50%", "GNN + fix 50%"), ("gnn + fix 70%", "GNN + fix 70%"),
    ("cascade 5%, trust-region repair", "Cascade 5%, trust-region repair"),
    ("cascade 1%, fix 70% repair", "Cascade 1%, fix-70% repair"), ("cascade 2%, fix 70% repair", "Cascade 2%, fix-70% repair"),
    ("cascade 5%, fix 70% repair", "Cascade 5%, fix-70% repair"), ("cascade 5%, fix 50% repair", "Cascade 5%, fix-50% repair"),
    ("cascade 2%, fix 70% repair, verified", "Cascade 2%, fix-70% repair, verified"),
    ("cascade 5%, fix 70% repair, verified", "Cascade 5%, fix-70% repair, verified"),
    ("gnn + qp layer (16 samples)", "GNN + QP layer, 16 samples"),
    ("16 samples, cascade 1%, fix 70% repair", "16 samples, cascade 1%, fix-70% repair"),
    ("16 samples, cascade 5%, fix 70% repair", "16 samples, cascade 5%, fix-70% repair"),
    ("16 samples, cascade 2%, fix 70% repair, verified", "16 samples, cascade 2%, verified"),
    ("16 samples, cascade 5%, fix 70% repair, verified", "16 samples, cascade 5%, verified"),
]


def pipeline() -> None:
    files = sorted(RAW.glob("pipeline_*.csv"))
    if not files:
        raise FileNotFoundError(2, "missing", "pipeline_*.csv")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df["feasible"] = df["feasible"].fillna(False).astype(bool)
    groups = [("test", "in-distribution"), ("large", "$N = 200$ and $300$"), ("real_test", "Nasdaq-100")]
    df["group"] = df["dataset"].replace({"test_n200": "large", "test_n300": "large"})
    rows, out = [], {}
    for key, label in PIPE_METHODS:
        row = {"Method": label}
        for g, _ in groups:
            d = df[(df.group == g)]
            x = d[d.method == key]
            c = d[d.method == "cplex (0.01% gap)"].set_index("instance")["seconds"]
            sp = (c / x.set_index("instance")["seconds"]).median()
            row[f"{g}|opt"] = (x.feasible & (x.gap <= 1e-4)).mean()
            row[f"{g}|gap"] = x.loc[x.feasible, "gap"].mean()
            row[f"{g}|time"] = x["seconds"].median()
            row[f"{g}|sp"] = sp
            out.setdefault(key, {})[g] = {"feasible": float(x.feasible.mean()), "optimal": float(row[f"{g}|opt"]),
                                          "gap_mean": float(row[f"{g}|gap"]), "gap_max": float(x.loc[x.feasible, "gap"].max()),
                                          "time_median": float(row[f"{g}|time"]), "time_mean": float(x["seconds"].mean()),
                                          "time_p90": float(x["seconds"].quantile(0.9)), "speedup": float(sp),
                                          "paths": x["path"].value_counts(normalize=True).to_dict() if "path" in x else {},
                                          "n": int(x["instance"].nunique())}  # fmt: skip
        rows.append(row)
    t = pd.DataFrame(rows)
    fm = {c: (pct if c.endswith("opt") else (lambda v: pct(v, 2)) if c.endswith("gap") else secs if c.endswith("time")
              else (lambda v: "--" if pd.isna(v) else f"{v:.1f}$\\times$")) for c in t.columns[1:]}  # fmt: skip
    latex_table(t, TABLES / "pipeline", formats=fm, rules_before=(2, 5, 6, 10, 12),
                header=["Method"] + ["optimal", "mean gap", "time", "speed-up"] * 3,
                groups=[("", 1)] + [(lab, 4) for _, lab in groups])  # fmt: skip
    NUMBERS["pipeline"] = out


# --------------------------------------------------------------------------- #
# Follow-up: tighter lower bounds and the flipped-region certificate
# --------------------------------------------------------------------------- #
GROUPS3 = [("test", "in-distribution"), ("large", "$N = 200$ and $300$"), ("real_test", "Nasdaq-100")]
BOUNDS = [("relax", "Relaxation (current)"), ("root", "CPLEX root with cuts"), ("bb_0.1s", "Branch-and-cut, 0.1 s"),
          ("bb_0.3s", "Branch-and-cut, 0.3 s"), ("fixcert", "Flipped-region certificate")]  # fmt: skip


def bounds() -> None:
    files = sorted(RAW.glob("bounds_test*.csv")) + sorted(RAW.glob("bounds_real_test.csv"))
    if not files:
        raise FileNotFoundError(2, "missing", "bounds_test.csv")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df["group"] = df["dataset"].replace({"test_n200": "large", "test_n300": "large"})
    rows, out = [], {}
    for key, label in BOUNDS:
        row = {"Bound": label}
        for g, _ in GROUPS3:
            d = df[df.group == g]
            gap = ((d["optimum"] - d[key]) / d["optimum"]).clip(lower=0)
            t = d[f"t_{key}"]
            row[f"{g}|gap"], row[f"{g}|proved"], row[f"{g}|time"] = gap.median(), (gap <= 1e-4).mean(), t.median()
            out.setdefault(key, {})[g] = {"gap_median": float(gap.median()), "gap_mean": float(gap.mean()),
                                          "proves_optimum": float((gap <= 1e-4).mean()), "time_median": float(t.median()),
                                          "n": int(len(d))}  # fmt: skip
        rows.append(row)
    t = pd.DataFrame(rows)
    fm = {c: ((lambda v: pct(v, 2)) if c.endswith("gap") else pct if c.endswith("proved") else secs) for c in t.columns[1:]}
    latex_table(t, TABLES / "bounds", formats=fm, rules_before=(4,),
                header=["Bound"] + ["median gap", "proves opt.", "time"] * 3,
                groups=[("", 1)] + [(lab, 3) for _, lab in GROUPS3])  # fmt: skip
    NUMBERS["bounds"] = out


def certificate() -> None:
    files = sorted(RAW.glob("pipeline_certified_*.csv"))
    if not files:
        raise FileNotFoundError(2, "missing", "pipeline_certified_*.csv")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    base = pd.concat([pd.read_csv(RAW / f"pipeline_{d}.csv") for d in df.dataset.unique()], ignore_index=True)
    cplex = base[base.method == "cplex (0.01% gap)"].set_index(["dataset", "instance"])["seconds"]
    df["feasible"] = df["feasible"].fillna(False).astype(bool)
    df["group"] = df["dataset"].replace({"test_n200": "large", "test_n300": "large"})
    df["cplex"] = cplex.reindex(pd.MultiIndex.from_frame(df[["dataset", "instance"]])).to_numpy()
    rows, out = [], {}
    for th in sorted(df.threshold.unique()):
        for cert, label in (("relax", "relaxation"), ("flipped", "flipped region")):
            row = {"Threshold": f"{100 * th:.0f}%", "Certificate": label}
            x0 = df[(df.threshold == th) & (df.certificate == cert)]
            res = {}
            for g, _ in GROUPS3:
                x = x0[x0.group == g]
                full = x["path"].isin(["fallback", "verified fallback"])
                ratio = x["seconds"] / x["cplex"]
                row[f"{g}|full"], row[f"{g}|max"] = full.mean(), x.loc[x.feasible, "gap"].max()
                row[f"{g}|med"], row[f"{g}|mean"] = (1 / ratio).median(), x["cplex"].mean() / x["seconds"].mean()
                res[g] = {"full_solve": float(full.mean()), "accepted": float((x["path"] == "accept").mean()),
                          "feasible": float(x.feasible.mean()), "optimal": float((x.feasible & (x.gap <= 1e-4)).mean()),
                          "gap_mean": float(x.loc[x.feasible, "gap"].mean()), "gap_max": float(row[f"{g}|max"]),
                          "speedup_median": float(row[f"{g}|med"]), "speedup_mean": float(row[f"{g}|mean"]),
                          "slower_than_cplex": float((ratio > 1).mean()), "worst_ratio": float(ratio.max()),
                          "time_median": float(x["seconds"].median()), "time_mean": float(x["seconds"].mean()),
                          "cplex_mean": float(x["cplex"].mean()), "n": int(len(x))}  # fmt: skip
            out.setdefault(f"{100 * th:.0f}%", {})[cert] = res
            rows.append(row)
    t = pd.DataFrame(rows)
    sp = lambda v: "--" if pd.isna(v) else f"{v:.1f}$\\times$"  # noqa: E731
    fm = {c: (pct if c.endswith("full") else (lambda v: pct(v, 2)) if c.endswith("max") else sp) for c in t.columns[2:]}
    latex_table(t, TABLES / "certificate", formats=fm, align="ll" + "r" * (len(t.columns) - 2), rules_before=(2, 4),
                header=["Threshold", "Certificate"] + ["full solve", "max gap", "median", "mean"] * 3,
                groups=[("", 2)] + [(lab, 4) for _, lab in GROUPS3])  # fmt: skip
    NUMBERS["certificate"] = out


ROUTES = [("accept", "Accepted after GNN + QP layer"), ("fix", "Fix-70% repair"), ("fallback", "Full CPLEX solve")]
PATHS_METHOD = "16 samples, cascade 1%, fix 70% repair"
RELAX_CERT_METHOD = "relax cert: 16 samples, cascade 1%, fix 70% repair"


def _sampled_with_cplex() -> pd.DataFrame:
    s = pd.concat([pd.read_csv(f) for f in sorted(RAW.glob("pipeline_sampled_*.csv"))], ignore_index=True)
    c = pd.concat([pd.read_csv(RAW / f"pipeline_{d}.csv") for d in s.dataset.unique()], ignore_index=True)
    cp = c[c.method == "cplex (0.01% gap)"].set_index(["dataset", "instance"])["seconds"]
    s["cplex"] = cp.reindex(pd.MultiIndex.from_frame(s[["dataset", "instance"]])).to_numpy()
    s["feasible"] = s["feasible"].fillna(False).astype(bool)
    s["optimal"] = s.feasible & (s.gap <= 1e-4)
    s["group"] = s["dataset"].replace({"test_n200": "large", "test_n300": "large"})
    return s


def pipeline_paths() -> None:
    """Where the instances of the 16-sample, 1% cascade go, and how long each route takes."""
    if not list(RAW.glob("pipeline_sampled_*.csv")):
        raise FileNotFoundError(2, "missing", "pipeline_sampled_*.csv")
    s = _sampled_with_cplex()
    x = s[s.method == PATHS_METHOD]
    groups = [("test", "in-distribution"), ("real_test", "Nasdaq-100"), ("large", "$N = 200$ and $300$")]
    rows, out = [], {}
    for key, label in ROUTES + [("all", "All instances"), ("cplex", "CPLEX alone, 0.01% gap")]:
        row = {"Route": label}
        for g, _ in groups + [("overall", "")]:
            d = x if g == "overall" else x[x.group == g]
            if key == "cplex":
                e, t = d, d["cplex"]
                share, opt = np.nan, np.nan
            else:
                e = d if key == "all" else d[d.path == key]
                t = e["seconds"]
                share, opt = len(e) / len(d), (e.optimal.mean() if len(e) else np.nan)
            out.setdefault(key, {})[g] = {"share": float(share), "optimal_in_route": float(opt),
                                          "optimal_of_all": float(e.optimal.sum() / len(d)) if key != "cplex" else np.nan,
                                          "within_1pct": float((e.feasible & (e.gap <= 1e-2)).mean()) if len(e) else np.nan,
                                          "gap_max": float(e.loc[e.feasible, "gap"].max()) if len(e) else np.nan,
                                          "time_median": float(t.median()) if len(t) else np.nan,
                                          "time_mean": float(t.mean()) if len(t) else np.nan,
                                          "cplex_mean": float(e["cplex"].mean()) if len(e) else np.nan, "n": int(len(e))}  # fmt: skip
            if g != "overall":
                row[f"{g}|share"], row[f"{g}|opt"] = share, opt
                row[f"{g}|med"], row[f"{g}|mean"] = (t.median(), t.mean()) if len(t) else (np.nan, np.nan)
        rows.append(row)
    t = pd.DataFrame(rows)
    fm = {c: (pct if c.endswith(("share", "opt")) else secs) for c in t.columns[1:]}
    latex_table(t, TABLES / "pipeline_paths", formats=fm, rules_before=(3, 4),
                header=["Route"] + ["share", "optimal", "median", "mean"] * 3,
                groups=[("", 1)] + [(lab, 4) for _, lab in groups])  # fmt: skip
    NUMBERS["pipeline_paths"] = out


def pipeline_figure() -> None:
    """(a) Per-instance time of the 1% cascade against CPLEX, by route. (b) Speed-up of the
    verified pipeline at 2% with each certificate."""
    files = sorted(RAW.glob("pipeline_certified_*.csv"))
    if not files or not list(RAW.glob("pipeline_sampled_*.csv")):
        raise FileNotFoundError(2, "missing", "pipeline_certified_*.csv")
    use_paper_style()
    s = _sampled_with_cplex()
    x = s[s.method == PATHS_METHOD]
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.75))
    ax = axes[0]
    lim = (0.005, 30)
    ax.plot(lim, lim, color=MUTED, lw=0.8)
    ax.plot(lim, [v / 10 for v in lim], color=MUTED, lw=0.6, ls=":")
    style = {"accept": ("nn", "accepted after GNN + QP"), "fix": ("hybrid", "fix-70% repair"), "fallback": ("mip", "full CPLEX solve")}
    for key, (fam, lab) in style.items():
        d = x[x.path == key]
        st = FAMILY[fam]
        ax.scatter(d["cplex"], d["seconds"], s=12, color=st["color"], marker=st["marker"], edgecolor="white",
                   linewidth=0.4, label=f"{lab} ({len(d)})", zorder=3)  # fmt: skip
    ax.set(xscale="log", yscale="log", xlim=lim, ylim=lim, xlabel="CPLEX time (s)", ylabel="pipeline time (s)")
    ax.set_title("(a) Cascade 1%, time by route")
    ax.legend(loc="upper left", fontsize=7, handletextpad=0.2, borderaxespad=0.2)

    ax = axes[1]
    c = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    base = pd.concat([pd.read_csv(RAW / f"pipeline_{d}.csv") for d in c.dataset.unique()], ignore_index=True)
    cp = base[base.method == "cplex (0.01% gap)"].set_index(["dataset", "instance"])["seconds"]
    c["cplex"] = cp.reindex(pd.MultiIndex.from_frame(c[["dataset", "instance"]])).to_numpy()
    c = c[(c.threshold == 0.02) & c.dataset.isin(["test", "real_test"])]
    for cert, lab, ls in (("relax", "relaxation bound", "--"), ("flipped", "flipped-region certificate", "-")):
        sp = np.sort((c.loc[c.certificate == cert, "cplex"] / c.loc[c.certificate == cert, "seconds"]).to_numpy())
        ax.step(sp, np.arange(1, len(sp) + 1) / len(sp), where="post", color=FAMILY["hybrid"]["color"], ls=ls, lw=1.4,
                label=f"{lab} (median {np.median(sp):.1f}$\\times$)")  # fmt: skip
    ax.axvline(1, color=MUTED, lw=0.8)
    ax.text(1.08, 0.03, "CPLEX speed", fontsize=7, color=MUTED)
    ax.set(xscale="log", xlabel=r"speed-up over CPLEX", ylabel="share of instances", ylim=(0, 1.02))
    ax.set_title("(b) Verified at 2%, by certificate")
    ax.legend(loc="lower right", fontsize=7)
    fig.tight_layout(w_pad=1.5)
    save(fig, FIGURES / "pipeline")


def sweep() -> None:
    """The unverified 16-sample pipeline over a range of acceptance thresholds."""
    files = sorted(RAW.glob("pipeline_sweep_*.csv"))
    if not files:
        raise FileNotFoundError(2, "missing", "pipeline_sweep_*.csv")
    x = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    base = pd.concat([pd.read_csv(RAW / f"pipeline_{d}.csv") for d in x.dataset.unique()], ignore_index=True)
    cp = base[base.method == "cplex (0.01% gap)"].set_index(["dataset", "instance"])["seconds"]
    x["cplex"] = cp.reindex(pd.MultiIndex.from_frame(x[["dataset", "instance"]])).to_numpy()
    x["feasible"] = x["feasible"].fillna(False).astype(bool)
    x["optimal"] = x.feasible & (x.gap <= 1e-4)
    x["group"] = x["dataset"].replace({"test_n200": "large", "test_n300": "large"})
    groups = [("test", "in-distribution"), ("real_test", "Nasdaq-100"), ("large", "$N = 200$ and $300$")]
    rows, out = [], {}
    for th, d0 in x.groupby("threshold"):
        row = {"Threshold": f"{100 * th:g}%"}
        for g, _ in groups + [("overall", "")]:
            d = d0 if g == "overall" else d0[d0.group == g]
            acc, rep = d[d.path == "accept"], d[d.path != "accept"]
            r = {"accepted": float(len(acc) / len(d)), "accepted_optimal": float(acc.optimal.mean()) if len(acc) else np.nan,
                 "repaired_optimal": float(rep.optimal.mean()) if len(rep) else np.nan, "full_solve": float((d.path == "fallback").mean()),
                 "feasible": float(d.feasible.mean()), "optimal": float(d.optimal.mean()),
                 "within_1pct": float((d.feasible & (d.gap <= 1e-2)).mean()), "gap_mean": float(d.gap.mean()), "gap_max": float(d.gap.max()),
                 "time_median": float(d.seconds.median()), "time_mean": float(d.seconds.mean()),
                 "time_accept_median": float(acc.seconds.median()) if len(acc) else np.nan,
                 "time_repair_median": float(rep.seconds.median()) if len(rep) else np.nan,
                 "time_repair_mean": float(rep.seconds.mean()) if len(rep) else np.nan,
                 "speedup_median": float((d.cplex / d.seconds).median()), "speedup_mean": float(d.cplex.mean() / d.seconds.mean()),
                 "slower_than_cplex": float((d.seconds > d.cplex).mean()), "n": int(len(d))}  # fmt: skip
            out.setdefault(f"{100 * th:g}%", {})[g] = r
            if g != "overall":
                row[f"{g}|acc"], row[f"{g}|opt"] = r["accepted"], r["optimal"]
                row[f"{g}|med"], row[f"{g}|mean"] = r["speedup_median"], r["speedup_mean"]
        rows.append(row)
    t = pd.DataFrame(rows)
    sp = lambda v: "--" if pd.isna(v) else f"{v:.1f}$\\times$"  # noqa: E731
    fm = {c: (pct if c.endswith(("acc", "opt")) else sp) for c in t.columns[1:]}
    latex_table(t, TABLES / "sweep", formats=fm, header=["Threshold"] + ["accepted", "optimal", "median", "mean"] * 3,
                groups=[("", 1)] + [(lab, 4) for _, lab in groups])  # fmt: skip
    NUMBERS["sweep"] = out


def relax_grid() -> None:
    """The GNN-relax pipeline on N = 200 and 300 over acceptance thresholds x fix coverages,
    against CPLEX timed in the same run."""
    files = sorted(RAW.glob("pipeline_relaxgrid_*.csv"))
    if not files:
        raise FileNotFoundError(2, "missing", "pipeline_relaxgrid_*.csv")
    x = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    x["feasible"] = x["feasible"].fillna(False).astype(bool)
    x["optimal"] = x.feasible & (x.gap <= 1e-4)
    cp = x[x.method == "cplex (0.01% gap)"].set_index("instance")["seconds"]
    x["cplex"] = x["instance"].map(cp)
    cand = x[x.method == "gnn-relax + qp layer (16 samples)"]
    g = x[x.method.str.startswith("relax grid")].copy()
    g["speedup"] = g.cplex / g.seconds
    g["repair_speedup"] = g.cplex / g.t_repair

    def summary(d: pd.DataFrame) -> dict:
        acc = d[d.path == "accept"]
        return {"accepted": float((d.path == "accept").mean()), "accepted_optimal": float(acc.optimal.mean()) if len(acc) else np.nan,
                "full_solve": float((d.path == "fallback").mean()), "feasible": float(d.feasible.mean()),
                "optimal": float(d.optimal.mean()), "within_1pct": float((d.feasible & (d.gap <= 1e-2)).mean()),
                "gap_mean": float(d.gap.mean()), "gap_max": float(d.gap.max()),
                "time_median": float(d.seconds.median()), "time_mean": float(d.seconds.mean()),
                "speedup_median": float(d.speedup.median()), "speedup_mean": float(d.cplex.mean() / d.seconds.mean()),
                "repair_time_median": float(d.t_repair.median()), "repair_speedup_median": float(d.repair_speedup.median()),
                "slower_than_cplex": float((d.seconds > d.cplex).mean()), "n": int(len(d))}  # fmt: skip

    out: dict = {"cplex": {}, "candidate": {}, "grid": {}}
    for n, d in [("all", x)] + list(x.groupby("n")):
        c = d[d.method == "cplex (0.01% gap)"]
        out["cplex"][str(n)] = {"time_median": float(c.seconds.median()), "time_mean": float(c.seconds.mean()), "n": int(len(c))}
        k = cand if n == "all" else cand[cand.n == n]
        out["candidate"][str(n)] = {"optimal": float(k.optimal.mean()), "feasible": float(k.feasible.mean()),
                                    "gap_mean": float(k.loc[k.feasible, "gap"].mean()), "gap_max": float(k.loc[k.feasible, "gap"].max()),
                                    "time_median": float(k.seconds.median())}  # fmt: skip
    ths, covs = sorted(g.threshold.unique()), sorted(g.coverage.unique())
    for (th, cv), d in g.groupby(["threshold", "coverage"]):
        key = f"{100 * th:g}%|{round(100 * cv)}%"
        out["grid"][key] = {"all": summary(d), **{str(n): summary(e) for n, e in d.groupby("n")}}

    rows = []
    for cv in covs:
        row = {"Coverage": f"{round(100 * cv)}%"}
        for th in ths:
            r = out["grid"][f"{100 * th:g}%|{round(100 * cv)}%"]["all"]
            row[f"{th}|opt"], row[f"{th}|med"], row[f"{th}|mean"] = r["optimal"], r["speedup_median"], r["speedup_mean"]
        rows.append(row)
    t = pd.DataFrame(rows)
    sp = lambda v: "--" if pd.isna(v) else f"{v:.1f}$\\times$"  # noqa: E731
    fm = {c: (pct if c.endswith("opt") else sp) for c in t.columns[1:]}
    acc = {th: out["grid"][f"{100 * th:g}%|{round(100 * covs[0])}%"]["all"]["accepted"] for th in ths}
    latex_table(t, TABLES / "relax_grid", formats=fm, header=["Coverage"] + ["optimal", "median", "mean"] * len(ths),
                groups=[("", 1)] + [(f"{100 * th:g}% ({100 * acc[th]:.0f}% accepted)", 3) for th in ths])  # fmt: skip
    NUMBERS["relax_grid"] = out

    # Figure: (a) speed-up of the repair alone by coverage and size, (b) share optimal by coverage and threshold.
    use_paper_style()
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.6))
    hyb = FAMILY["hybrid"]["color"]
    ax = axes[0]
    rep = g[g.threshold == ths[0]]
    for n, ls in ((200, ":"), (300, "-")):
        m = rep[rep.n == n].groupby("coverage").repair_speedup.median()
        ax.plot(100 * m.index, m.to_numpy(), color=hyb, ls=ls, marker="^")
        ax.annotate(f"$N = {n}$", (100 * m.index[-1], m.iloc[-1]), xytext=(4, 0), textcoords="offset points",
                    va="center", fontsize=7.5, color=MUTED)  # fmt: skip
    ax.axhline(1, color=FAMILY["mip"]["color"], lw=1.0)
    ax.annotate("CPLEX alone", (100 * covs[0], 1), xytext=(0, 3), textcoords="offset points", fontsize=7.5, color=MUTED)
    ax.set_yscale("log")
    ax.set_yticks([1, 2, 5, 10], ["1$\\times$", "2$\\times$", "5$\\times$", "10$\\times$"])
    ax.set_yticks([], minor=True)
    ax.set_xlim(100 * covs[0] - 4, 100 * covs[-1] + 12)
    ax.set(xlabel="coverage: share of binaries fixed (%)", ylabel="median speed-up of the repair")
    ax.set_title("(a) Fix-and-solve repair, by size")

    ax = axes[1]
    ramp = ["#9fd9c2", "#5cbf98", "#1baf7a", "#0e6b4a"]  # one hue, light to dark = loose to strict threshold
    for th, col in zip(sorted(ths, reverse=True), ramp):
        m = g[g.threshold == th].groupby("coverage").optimal.mean()
        ax.plot(100 * m.index, 100 * m.to_numpy(), color=col, marker="^")
        dy = {0.0001: 5, 0.001: -5}.get(round(th, 6), 0)  # the two strict thresholds end at nearly the same point
        ax.annotate(f"{100 * th:g}%", (100 * m.index[-1], 100 * m.iloc[-1]), xytext=(4, dy), textcoords="offset points",
                    va="center", fontsize=7.5, color=MUTED)  # fmt: skip
    ax.set_xlim(100 * covs[0] - 4, 100 * covs[-1] + 12)
    ax.set_ylim(0, 105)
    ax.set(xlabel="coverage: share of binaries fixed (%)", ylabel="optimal portfolio returned (%)")
    ax.set_title("(b) Optimal share, by acceptance threshold")
    fig.tight_layout(w_pad=1.5)
    save(fig, FIGURES / "relax_grid")


def relax_pipeline() -> None:
    """The 16-sample, 1%, fix-70% pipeline with the plain GNN against the GNN that reads the relaxation,
    stage by stage: candidate, acceptance, repair, full solve."""
    files = sorted(RAW.glob("pipeline_relaxpipe_*.csv"))
    if not files or not list(RAW.glob("pipeline_sampled_*.csv")):
        raise FileNotFoundError(2, "missing", "pipeline_relaxpipe_*.csv")

    def prep(d: pd.DataFrame) -> pd.DataFrame:
        d = d.copy()
        d["feasible"] = d["feasible"].fillna(False).astype(bool)
        d["optimal"] = d.feasible & (d.gap <= 1e-4)
        return d

    r = prep(pd.concat([pd.read_csv(f) for f in files + sorted(RAW.glob("pipeline_relaxgrid_*.csv"))], ignore_index=True))
    cp = r[r.method == "cplex (0.01% gap)"].set_index(["dataset", "instance"])["seconds"]
    r["cplex"] = cp.reindex(pd.MultiIndex.from_frame(r[["dataset", "instance"]])).to_numpy()
    r_cand = r[r.method == "gnn-relax + qp layer (16 samples)"]
    r_pipe = r[r.method.str.startswith("relax grid") & (r.threshold == 0.01) & (r.coverage == 0.7)]
    s = prep(_sampled_with_cplex())
    s_cand, s_pipe = s[s.method == "gnn + qp layer (16 samples)"], s[s.method == PATHS_METHOD]
    # Verified GNN-relax variants (exp6 --relax-certified), with CPLEX timed in their own run.
    variants = [("gnn", "GNN", s_cand, s_pipe), ("gnn_relax", "GNN-relax", r_cand, r_pipe)]
    cert_files = sorted(RAW.glob("pipeline_relaxcert_*.csv"))
    if cert_files:
        v_all = prep(pd.concat([pd.read_csv(f) for f in cert_files], ignore_index=True))
        vcp = v_all[v_all.method == "cplex (0.01% gap)"].set_index(["dataset", "instance"])["seconds"]
        v_all["cplex"] = vcp.reindex(pd.MultiIndex.from_frame(v_all[["dataset", "instance"]])).to_numpy()
        for tag, label, suffix in (("gnn_relax_verified_relax", "GNN-relax, verified (relaxation)", "relaxation certificate"),
                                   ("gnn_relax_verified_flipped", "GNN-relax, verified (flipped region)", "flipped-region certificate")):  # fmt: skip
            variants.append((tag, label, None, v_all[v_all.method == f"{RELAX_CERT_METHOD}, verified, {suffix}"]))
    per_group = len(variants)
    groups = [("test", "In-distribution"), ("real_test", "Nasdaq-100"), ("test_n200", "$N = 200$"), ("test_n300", "$N = 300$")]
    rows, out = [], {}
    for g, glabel in groups:
        for tag, label, cand, pipe in variants:
            d = pipe[pipe.dataset == g]
            # The verified variants use the GNN-relax candidate; their candidate columns are left blank.
            c = cand[cand.dataset == g] if cand is not None else r_cand[r_cand.dataset == g]
            acc = d[d.path == "accept"]
            bad = set(c.loc[~c.feasible, "instance"])
            v = {"n": int(len(d)), "candidate_infeasible": int(len(bad)), "candidate_optimal": float(c.optimal.mean()),
                 "accepted": float((d.path == "accept").mean()), "accepted_optimal": float(acc.optimal.mean()) if len(acc) else np.nan,
                 "repaired": float((d.path == "fix").mean()),
                 "full_solve": int(d.path.isin(["fallback", "verified fallback"]).sum()),
                 "verified_fallback": int((d.path == "verified fallback").sum()),
                 "final_infeasible": int((~d.feasible).sum()), "optimal": float(d.optimal.mean()),
                 "within_1pct": float((d.feasible & (d.gap <= 1e-2)).mean()), "gap_mean": float(d.gap.mean()), "gap_max": float(d.gap.max()),
                 "time_median": float(d.seconds.median()), "time_mean": float(d.seconds.mean()),
                 "cplex_median": float(d.cplex.median()), "cplex_mean": float(d.cplex.mean()),
                 "speedup_median": float((d.cplex / d.seconds).median()), "speedup_mean": float(d.cplex.mean() / d.seconds.mean()),
                 "slower_than_cplex": float((d.seconds > d.cplex).mean()),
                 "infeasible_candidates_repaired_optimal": int(d[d.instance.isin(bad)].optimal.sum()),
                 "infeasible_candidate_instances": sorted(bad)}  # fmt: skip
            out.setdefault(g, {})[tag] = v
            row = {"Instances": glabel, "Candidate": label, **{k: v[k] for k in (
                "candidate_infeasible", "candidate_optimal", "accepted", "full_solve", "optimal", "within_1pct",
                "gap_mean", "gap_max", "time_median", "speedup_median", "speedup_mean")}}  # fmt: skip
            if cand is None:
                row["candidate_infeasible"] = row["candidate_optimal"] = np.nan
            rows.append(row)
    t = pd.DataFrame(rows)
    t.loc[t.index % per_group != 0, "Instances"] = ""
    sp = lambda v: "--" if pd.isna(v) else f"{v:.1f}$\\times$"  # noqa: E731
    p2 = lambda v: pct(v, 2)  # noqa: E731
    blank = lambda f: (lambda v: "" if pd.isna(v) else f(v))  # noqa: E731
    fm = {"candidate_infeasible": blank(lambda v: str(int(v))), "candidate_optimal": blank(pct), "accepted": pct,
          "full_solve": str, "optimal": pct, "within_1pct": pct, "gap_mean": p2, "gap_max": p2, "time_median": secs,
          "speedup_median": sp, "speedup_mean": sp}  # fmt: skip
    latex_table(t, TABLES / "relax_pipeline", formats=fm, align="ll" + "r" * 11,
                rules_before=tuple(per_group * i for i in range(1, len(groups))),
                header=["Instances", "Candidate", "infeasible", "optimal", "accepted", "full solve", "optimal",
                        "within 1%", "mean gap", "max gap", "median time", "median", "mean"],
                groups=[("", 2), ("candidate", 2), ("route", 2), ("returned portfolio", 4), ("time and speed-up", 3)])  # fmt: skip
    NUMBERS["relax_pipeline"] = out


# --------------------------------------------------------------------------- #
def training() -> None:
    files = sorted(RAW.glob("training_summary_*.csv"))
    if not files:
        raise FileNotFoundError(2, "missing", "training_summary_*.csv")
    t = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    NUMBERS["training"] = t.set_index("model").to_dict("index")


def _clean(obj):
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        return None if not np.isfinite(obj) else float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def main() -> None:
    steps = [datasets, training, mip_baseline, accuracy, hybrid, sensitivity, runtime, backtest, pipeline, pipeline_paths, pipeline_figure, sweep, relax_grid, relax_pipeline, bounds, certificate]
    only = sys.argv[1:]
    for step in steps:
        if only and step.__name__ not in only:
            continue
        try:
            step()
            print(f"ok       {step.__name__}")
        except FileNotFoundError as err:
            print(f"skipped  {step.__name__}: missing {Path(str(err.filename)).name}")
    path = PAPER / "numbers.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    old = json.loads(path.read_text()) if path.exists() else {}
    path.write_text(json.dumps(_clean({**old, **NUMBERS}), indent=1))


if __name__ == "__main__":
    main()
