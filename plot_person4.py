"""Person 4 charts: simulated annealing and the genetic algorithm vs. their greedy start.

    python plot_person4.py results/p4/*.csv --out results/p4

Reads evaluate.py CSVs (any number, rows for greedy_reading / anneal / genetic), averages per
(scorer, size, search) and writes:
    person4_accuracy.png  neighbor and direct accuracy vs. puzzle size, one column per scorer
    person4_cost.png      runtime and node expansions vs. puzzle size
    person4_summary.csv   the averages behind both charts
"""
import argparse
import collections
import csv
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SEARCHES = [("greedy_reading", "Greedy (start)", "#257de0", "o"),
            ("anneal", "Simulated annealing", "#f47230", "s"),
            ("genetic", "Genetic algorithm", "#00b894", "^")]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
SCORER_NAMES = {"gradient": "Gradient scorer", "color": "Color scorer", "shape": "Shape scorer",
                "learned": "Learned scorer"}


def load(paths):
    rows = []
    for p in paths:
        rows += [r for r in csv.DictReader(open(p)) if "puzzle_id" in r]   # skip our own summary file
    return rows


def summarize(rows):
    agg = collections.defaultdict(list)
    for r in rows:
        agg[(r["scorer"], int(r["R"]), int(r["C"]), r["search"])].append(r)
    out = []
    for (sc, R, C, se), rs in sorted(agg.items(), key=lambda kv: (kv[0][0], kv[0][1] * kv[0][2], kv[0][3])):
        f = lambda k: float(np.mean([float(r[k]) for r in rs]))
        out.append(dict(scorer=sc, size=f"{R}x{C}", pieces=R * C, search=se, n=len(rs),
                        neighbor_acc=f("neighbor_acc"), direct_acc=f("direct_acc"), runtime_s=f("runtime_s"),
                        nodes=f("nodes"), timeout_rate=float(np.mean([r["timed_out"] == "True" for r in rs]))))
    return out


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bdbdbd")
    ax.tick_params(colors=TEXT2, labelsize=9, length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def end_labels(ax, ys_by_search, xpos, fmt):
    """Name each line at its right end; nudge apart labels that would collide."""
    items = sorted([(y, se) for se, y in ys_by_search.items() if y is not None])
    log = ax.get_yscale() == "log"
    tr = (lambda v: np.log10(v)) if log else (lambda v: v)
    lo, hi = map(tr, ax.get_ylim())
    gap = (hi - lo) * 0.07
    placed = []
    for y, se in items:
        ty = tr(y)
        ty = ty if not placed or ty - placed[-1] >= gap else placed[-1] + gap
        placed.append(ty)
        yy = 10 ** ty if log else ty
        label = dict((s, l) for s, l, _, _ in SEARCHES)[se]
        ax.annotate(f"{label.split(' (')[0]}  {fmt(y)}", (xpos, y), xytext=(xpos + 0.15, yy),
                    textcoords="data", va="center", fontsize=8.5, color=TEXT, annotation_clip=False)


def line_panel(ax, summ, scorer, metric, sizes, title, pct=True, log=False, fmt=None):
    xs = np.arange(len(sizes))
    ends = {}
    for k, (se, label, color, marker) in enumerate(SEARCHES):
        pts = {s["size"]: s[metric] for s in summ if s["scorer"] == scorer and s["search"] == se}
        y = np.array([pts.get(sz, np.nan) for sz in sizes], float)
        if pct:
            y = y * 100
        jit = (k - 1) * 0.06                       # small offset so identical points stay visible
        ax.plot(xs + jit, y, color=color, linewidth=2, marker=marker, markersize=8, label=label,
                markeredgecolor="white", markeredgewidth=1.5, zorder=3 + k)
        ends[se] = y[~np.isnan(y)][-1] if np.isfinite(y).any() else None
    style(ax)
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{s.replace('x', '×')}\n{eval(s.replace('x', '*'))} pcs" for s in sizes])
    ax.set_xlim(-0.3, len(sizes) - 1 + 1.35)
    if pct:
        ax.set_ylim(0, 105)
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.0f}%"))
    if log:
        ax.set_yscale("log")
    ax.set_title(title, loc="left", fontsize=10.5, color=TEXT, pad=8)
    end_labels(ax, ends, len(sizes) - 1, (lambda v: f"{v:.0f}%") if pct else fmt)


def compact(v):
    for div, suf in ((1e6, "M"), (1e3, "k")):
        if v >= div:
            return f"{v / div:.1f}{suf}"
    return f"{v:.2g}" if v < 10 else f"{v:.0f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csvs", nargs="+")
    ap.add_argument("--out", default="results/p4")
    a = ap.parse_args()
    paths = [p for g in a.csvs for p in glob.glob(g)]
    summ = summarize(load(paths))
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "person4_summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summ[0]))
        w.writeheader()
        w.writerows(summ)

    order = {"gradient": 0, "color": 1, "shape": 2, "learned": 3}
    scorers = sorted({s["scorer"] for s in summ}, key=lambda s: order.get(s, 9))
    sizes = sorted({s["size"] for s in summ}, key=lambda s: eval(s.replace("x", "*")))
    n_puz = {sz: max(s["n"] for s in summ if s["size"] == sz) for sz in sizes}
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": TEXT})

    # ---- accuracy
    fig, axes = plt.subplots(2, len(scorers), figsize=(5.6 * len(scorers), 7.6), squeeze=False)
    for j, sc in enumerate(scorers):
        name = SCORER_NAMES.get(sc, sc)
        line_panel(axes[0, j], summ, sc, "neighbor_acc", sizes, f"Neighbor accuracy · {name}")
        line_panel(axes[1, j], summ, sc, "direct_acc", sizes, f"Direct accuracy · {name}")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper left", ncol=3, frameon=False, fontsize=9.5, bbox_to_anchor=(0.01, 0.975))
    fig.suptitle("Annealing and the genetic algorithm vs. their greedy start", x=0.01, y=0.995, ha="left",
                 fontsize=13, fontweight="bold")
    fig.text(0.01, 0.015, "Mean over puzzles per size (n = " + ", ".join(f"{s.replace('x', '×')}: {n_puz[s]}"
             for s in sizes) + "). Oracle pieces, 30 s limit per run, seed 0. Both searches start from "
             "the greedy solution.", fontsize=8, color=TEXT2)
    fig.tight_layout(rect=(0, 0.03, 1, 0.955))
    fig.savefig(os.path.join(a.out, "person4_accuracy.png"), dpi=200, facecolor="white")

    # ---- cost (first scorer only: runtime and nodes don't depend much on the scorer)
    sc = scorers[0]
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.4))
    line_panel(axes[0], summ, sc, "runtime_s", sizes, "Runtime per puzzle (s, log scale)", pct=False, log=True,
               fmt=lambda v: f"{compact(v)} s")
    line_panel(axes[1], summ, sc, "nodes", sizes, "Node expansions (log scale)", pct=False, log=True, fmt=compact)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper left", ncol=3, frameon=False, fontsize=9.5, bbox_to_anchor=(0.01, 0.93))
    fig.suptitle(f"Search cost · {SCORER_NAMES.get(sc, sc)}", x=0.01, y=0.99, ha="left", fontsize=13,
                 fontweight="bold")
    fig.text(0.01, 0.015, "Annealing runs until its iteration budget or the 30 s limit; the genetic algorithm "
             "stops after 80 generations without improvement (or the limit).\n6 runs shared the CPU, so "
             "times are inflated; compare the methods, not the absolute numbers.", fontsize=8, color=TEXT2)
    fig.tight_layout(rect=(0, 0.08, 1, 0.9))
    fig.savefig(os.path.join(a.out, "person4_cost.png"), dpi=200, facecolor="white")

    # ---- one panel for a slide: neighbor accuracy with the first scorer
    fig, ax = plt.subplots(figsize=(8, 4.5))
    line_panel(ax, summ, sc, "neighbor_acc", sizes, "")
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, loc="upper left", ncol=3, frameon=False, fontsize=10, bbox_to_anchor=(0.01, 0.885))
    fig.suptitle("Neither search improves on its greedy start", x=0.01, y=0.985, ha="left", fontsize=14,
                 fontweight="bold")
    fig.text(0.01, 0.905, f"Neighbor accuracy, {SCORER_NAMES.get(sc, sc).lower()}, mean of "
             f"{sum(n_puz.values())} puzzles", fontsize=10, color=TEXT2)
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    fig.savefig(os.path.join(a.out, "person4_slide.png"), dpi=200, facecolor="white")

    for s in summ:
        print(f"{s['scorer']:9s} {s['size']:6s} {s['search']:15s} n={s['n']:2d} neighbor={s['neighbor_acc']:.3f} "
              f"direct={s['direct_acc']:.3f} t={s['runtime_s']:7.2f}s nodes={s['nodes']:.0f}")


if __name__ == "__main__":
    main()
