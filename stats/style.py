"""Shared look of the paper's figures and tables.

Figures: Computer Modern text to match the paper, thin marks, a light grid,
one y-axis per panel. Colour follows the method family, never rank:

    MIP (CPLEX)      blue      solid line, circles
    network only     orange    dashed line, squares
    hybrid           aqua      dash-dot line, triangles
    heuristic        grey      dotted line, diamonds

The three hues are the first three slots of a palette validated for
colour-vision-deficient readers on all pairs; line style and marker repeat the
encoding so the figures also read in grey-scale print.

Tables: `latex_table` writes a booktabs `tabular` that the paper \\input's, so
every number in a table comes straight from results/raw.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd

FAMILY = {
    "mip": dict(color="#2a78d6", ls="-", marker="o"),
    "nn": dict(color="#eb6834", ls="--", marker="s"),
    "hybrid": dict(color="#1baf7a", ls="-.", marker="^"),
    "heuristic": dict(color="#6b6a66", ls=":", marker="D"),
}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
WIDTH = 6.5  # text width of the paper in inches


def use_paper_style() -> None:
    mpl.rcParams.update({
        "font.family": "serif", "font.serif": ["cmr10", "DejaVu Serif"], "mathtext.fontset": "cm",
        "axes.formatter.use_mathtext": True, "axes.unicode_minus": False,
        "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9, "legend.fontsize": 8,
        "xtick.labelsize": 8, "ytick.labelsize": 8,
        "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": MUTED, "ytick.color": MUTED, "axes.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "lines.linewidth": 1.5, "lines.markersize": 4.5, "legend.frameon": False,
        "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
        "pdf.fonttype": 42,
    })  # fmt: skip


def save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_suffix(".pdf"))  # vector, for pdflatex
    fig.savefig(path.with_suffix(".png"))  # preview
    plt.close(fig)


# ---- number formats -------------------------------------------------------- #
def pct(x, digits: int = 1) -> str:
    if pd.isna(x):
        return "--"
    text = f"{100 * x:.{digits}f}"
    return ("0" + text[2:] if text.startswith("-0") and float(text) == 0 else text) + "%"


def num(x, digits: int = 2) -> str:
    return "--" if pd.isna(x) else f"{x:.{digits}f}"


def sci(x) -> str:
    if pd.isna(x):
        return "--"
    if x == 0:
        return "0"
    mant, exp = f"{x:.1e}".split("e")
    return f"${mant}\\times 10^{{{int(exp)}}}$"


def secs(x) -> str:
    """Seconds with a sensible unit."""
    if pd.isna(x):
        return "--"
    if x < 0.1:
        return f"{1000 * x:.1f} ms"
    return f"{x:.2f} s"


def count(x) -> str:
    return "--" if pd.isna(x) else f"{int(round(x)):,}"


def tex_escape(text: str) -> str:
    """Escape LaTeX specials outside $...$ math segments."""
    parts = text.split("$")
    for i in range(0, len(parts), 2):  # even pieces are text, odd pieces are math
        for ch in ("\\", "&", "%", "#", "_"):
            if ch == "\\":
                continue  # headers may contain LaTeX commands on purpose
            parts[i] = parts[i].replace(ch, "\\" + ch)
    return "$".join(parts)


def latex_table(df: pd.DataFrame, path: Path, formats: dict | None = None, align: str | None = None,
                rules_before: tuple = (), header: list | None = None, groups: list | None = None) -> None:  # fmt: skip
    """Write `df` as a booktabs tabular (first column left-aligned, others right).

    formats        {column: function value -> str}; strings pass through
    align          column specification, e.g. "llrr"
    rules_before   row indices that get a \midrule above them (group breaks)
    header         replacement header cells (LaTeX allowed, math in $...$)
    groups         optional top header row as (label, span) pairs; a label of ""
                   leaves the span empty, others get a \cmidrule underneath
    The same data is written next to it as .csv.
    """
    formats = formats or {}
    cols = list(df.columns)
    align = align or "l" + "r" * (len(cols) - 1)
    lines = [f"\\begin{{tabular}}{{@{{}}{align}@{{}}}}", "\\toprule"]
    if groups:
        cells, rules, at = [], [], 1
        for label, span in groups:
            cells.append(f"\\multicolumn{{{span}}}{{c}}{{{tex_escape(label)}}}" if label else ("&" * (span - 1)).join(["", ""]) if span > 1 else "")
            if label:
                rules.append(f"\\cmidrule(lr){{{at}-{at + span - 1}}}")
            at += span
        lines.append(" & ".join(cells) + " \\\\")
        lines.append(" ".join(rules))
    head = header or cols
    lines.append(" & ".join(tex_escape(str(h)) for h in head) + " \\\\")
    lines.append("\\midrule")
    for r, (_, row) in enumerate(df.iterrows()):
        if r in rules_before:
            lines.append("\\midrule")
        vals = []
        for c in cols:
            v = row[c]
            vals.append(tex_escape(formats[c](v) if c in formats else ("--" if pd.isna(v) else str(v))))
        lines.append(" & ".join(vals) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.with_suffix(".tex").write_text("\n".join(lines) + "\n")
    df.to_csv(path.with_suffix(".csv"), index=False)
