"""Draw the figures of the report from the tables in results/summary.

Figure 1: reproduction of L24 Fig. 3 and the obstacle-hit rate against NFE with exact velocities.
Figure 2: obstacle-hit rate against NFE for trained networks under the three couplings.
Figure 3: obstacle-hit rate against network width at a small and a large NFE.
Kept in the repository: the README gives one command per figure.

Run from the repository root, for example:  uv run python -m scripts.make_figures --figure 1
"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from fewstep_flow_modes.mixture import OBSTACLE_HALF_WIDTH  # noqa: E402

# One fixed color per coupling (first three slots of a colorblind-checked categorical palette).
COLORS = {"independent": "#257de0", "population_ot": "#f47230", "minibatch_ot": "#00b894"}
LABELS = {"independent": "independent", "population_ot": "population OT", "minibatch_ot": "minibatch OT"}
TEXT = "#333333"
GRID = "#dddddd"
OBSTACLE_FILL = "#e6e6e6"
TEXT_WIDTH_INCHES = 5.5  # NeurIPS text width

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.edgecolor": "#999999",
    "axes.labelcolor": TEXT, "xtick.color": TEXT, "ytick.color": TEXT, "text.color": TEXT,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.5,
    "pdf.fonttype": 42,
})


def read_rows(path):
    with open(path) as handle:
        return list(csv.DictReader(handle))


def summarize(rows, keys, value="obstacle_hit_rate"):
    """Group rows by keys and return {key tuple: (mean, std, n)} over seeds."""
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in keys)].append(float(row[value]))
    return {k: (float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else 0.0, len(v))
            for k, v in groups.items()}


def style_rate_axis(ax, floor):
    ax.set_yscale("log")
    ax.set_ylim(bottom=floor)
    ax.grid(True, which="major", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def nfe_axis(ax, nfe_values):
    ax.set_xscale("log", base=2)
    ax.set_xticks(nfe_values)
    ax.set_xticklabels([str(n) for n in nfe_values])
    ax.set_xlabel("NFE")


def figure_1(summary_root, out_path):
    hist = np.load(summary_root / "reproduction" / "reproduction_hist.npz")
    exact = summarize(read_rows(summary_root / "exact_nfe" / "exact_nfe.csv"), ["coupling", "solver", "nfe"])

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(TEXT_WIDTH_INCHES, 1.9), gridspec_kw={"width_ratios": [1.1, 1]})
    edges = hist["edges"]
    centers = 0.5 * (edges[:-1] + edges[1:])
    ax_a.axvspan(-OBSTACLE_HALF_WIDTH, OBSTACLE_HALF_WIDTH, color=OBSTACLE_FILL, zorder=0)
    ax_a.text(0, 0.98, "obstacle", transform=ax_a.get_xaxis_transform(), ha="center", va="top", fontsize=7)
    ax_a.bar(centers, hist["reference"], width=edges[1] - edges[0], color=COLORS["independent"], linewidth=0)
    ax_a.axvline(0.0, ymax=0.85, color=TEXT, linewidth=1.0, linestyle=(0, (3, 2)))
    ax_a.text(0.04, 0.06, "one Euler\nstep", transform=ax_a.get_xaxis_transform(), va="bottom", fontsize=7)
    ax_a.set_xlabel("action $a$")
    ax_a.set_ylabel("count")
    ax_a.set_title("(a) exact velocity, 200 Heun steps", loc="left")

    for solver, style in (("euler", "-"), ("heun", "--")):
        nfes = sorted(int(n) for c, s, n in exact if c == "independent" and s == solver)
        means = [exact[("independent", solver, str(n))][0] for n in nfes]
        ax_b.plot(nfes, means, style, color=COLORS["independent"], marker="o", markersize=3.5,
                  label=f"independent, {solver.capitalize()}")
    # The exact OT velocity puts no sample in the obstacle at any NFE; a zero cannot be drawn on
    # a log axis, so the figure caption states it.
    nfe_axis(ax_b, [1, 2, 4, 8, 16])
    style_rate_axis(ax_b, 1e-4)
    ax_b.set_ylabel("obstacle-hit rate")
    ax_b.set_title("(b) exact velocity vs. NFE", loc="left")
    ax_b.legend(frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(out_path)
    print(f"Wrote {out_path}")


def figure_2(summary_root, out_path, width):
    trained = summarize(read_rows(summary_root / "main_1d" / "main_1d.csv"), ["coupling", "width", "solver", "nfe"])
    exact = summarize(read_rows(summary_root / "exact_nfe" / "exact_nfe.csv"), ["coupling", "solver", "nfe"])
    nfe_values = sorted({int(k[3]) for k in trained})
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH_INCHES, 2.0), sharey=True)
    floor = 3e-6
    for ax, solver in zip(axes, ("euler", "heun")):
        exact_nfes = sorted(int(n) for c, s, n in exact if c == "independent" and s == solver)
        ax.plot(exact_nfes, [exact[("independent", solver, str(n))][0] for n in exact_nfes], ":",
                color=COLORS["independent"], linewidth=1.2, label="independent, exact velocity")
        for coupling in ("independent", "population_ot", "minibatch_ot"):
            nfes = [n for n in nfe_values if (coupling, str(width), solver, str(n)) in trained]
            stats = [trained[(coupling, str(width), solver, str(n))] for n in nfes]
            means = np.maximum([s[0] for s in stats], floor)
            stds = np.array([s[1] for s in stats])
            ax.errorbar(nfes, means, yerr=[np.minimum(stds, means - floor), stds], color=COLORS[coupling],
                        marker="o", markersize=3.5, capsize=2, label=LABELS[coupling])
        nfe_axis(ax, nfe_values)
        style_rate_axis(ax, floor)
        ax.set_title(f"({'ab'[solver == 'heun']}) trained, {solver.capitalize()}", loc="left")
    axes[0].set_ylabel("obstacle-hit rate")
    axes[1].legend(frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(out_path)
    print(f"Wrote {out_path}")


def figure_3(summary_root, out_path, nfe_small, nfe_large):
    trained = summarize(read_rows(summary_root / "main_1d" / "main_1d.csv"), ["coupling", "width", "solver", "nfe"])
    widths = sorted({int(k[1]) for k in trained})
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH_INCHES, 2.0), sharey=True)
    floor = 3e-6
    for ax, nfe, letter in ((axes[0], nfe_small, "a"), (axes[1], nfe_large, "b")):
        for coupling in ("independent", "population_ot", "minibatch_ot"):
            stats = [trained[(coupling, str(w), "euler", str(nfe))] for w in widths]
            means = np.maximum([s[0] for s in stats], floor)
            stds = np.array([s[1] for s in stats])
            ax.errorbar(widths, means, yerr=[np.minimum(stds, means - floor), stds], color=COLORS[coupling],
                        marker="o", markersize=3.5, capsize=2, label=LABELS[coupling])
        ax.set_xscale("log", base=2)
        ax.set_xticks(widths)
        ax.set_xticklabels([str(w) for w in widths])
        ax.set_xlabel("width (units per hidden layer)")
        style_rate_axis(ax, floor)
        ax.set_title(f"({letter}) Euler, NFE = {nfe}", loc="left")
    axes[0].set_ylabel("obstacle-hit rate")
    axes[1].legend(frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(out_path)
    print(f"Wrote {out_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--figure", type=int, choices=(1, 2, 3), required=True, help="Which figure to draw.")
    parser.add_argument("--width", type=int, default=256, help="Network width shown in Figure 2.")
    parser.add_argument("--nfe-small", type=int, default=1, help="Small NFE shown in Figure 3 (a).")
    parser.add_argument("--nfe-large", type=int, default=128, help="Large NFE shown in Figure 3 (b).")
    parser.add_argument("--summary-root", default="results/summary", help="Folder with the result tables.")
    parser.add_argument("--out-dir", default="paper/figures", help="Folder for the figure files.")
    args = parser.parse_args()
    summary_root = Path(args.summary_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"figure_{args.figure}.pdf"
    if args.figure == 1:
        figure_1(summary_root, out_path)
    elif args.figure == 2:
        figure_2(summary_root, out_path, args.width)
    else:
        figure_3(summary_root, out_path, args.nfe_small, args.nfe_large)


if __name__ == "__main__":
    main()
