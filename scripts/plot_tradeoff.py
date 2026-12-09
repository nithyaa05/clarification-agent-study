"""Plot question rate against error rate for each policy (the proposal's main figure).

    python scripts/plot_tradeoff.py                      # every results/<model>/summary.json
    python scripts/plot_tradeoff.py --models api,open --metric irreversible_error_rate

One panel per model, one labelled point per policy. Writes results/tradeoff_<metric>.png
and a CSV of the plotted numbers next to it (the table view of the figure).
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import PercentFormatter  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
X = "clarification_rate"
LABELS = {"wrong_action_rate": "Wrong-action rate", "irreversible_error_rate": "Irreversible-error rate",
          "task_success_rate": "Task success rate"}
MARK = "#257de0"        # one series per panel: identity is carried by the text labels
TEXT, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"


def load(models: list[str] | None) -> dict[str, dict]:
    paths = ([RESULTS / m / "summary.json" for m in models] if models
             else sorted(RESULTS.glob("*/summary.json")))
    out = {}
    for p in paths:
        if not p.exists():
            raise SystemExit(f"{p} not found: run `experiments.py run --model {p.parent.name}` first")
        out[p.parent.name] = json.loads(p.read_text())
    if not out:
        raise SystemExit("no results/*/summary.json yet")
    return out


def points(summary: dict, metric: str) -> list[tuple[str, float, float]]:
    return [(name, s["overall"][X], s["overall"][metric]) for name, s in summary["policies"].items()]


def plot(data: dict[str, dict], metric: str, out: Path) -> None:
    # Error rates are small: zoom in so the policies do not all sit on the x axis.
    ytop = max(0.1, 1.3 * max(y for s in data.values() for _, _, y in points(s, metric)))
    fig, axes = plt.subplots(1, len(data), figsize=(4.6 * len(data), 4.2), sharex=True, sharey=True,
                             squeeze=False)
    for ax, (key, summary) in zip(axes[0], data.items()):
        meta = summary["meta"]
        ax.set_title(f"{key}: {meta['model']}  (n={meta['instances']})", fontsize=10, color=TEXT, loc="left")
        ax.set_xlabel("Question rate (episodes with a clarifying question)", fontsize=9, color=MUTED)
        ax.set_xlim(-0.05, 1.05)
        ax.set_ylim(-0.05, 1.05) if metric == "task_success_rate" else ax.set_ylim(-0.005, ytop)
        ax.xaxis.set_major_formatter(PercentFormatter(1.0))
        ax.yaxis.set_major_formatter(PercentFormatter(1.0))
        ax.grid(color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
        ax.tick_params(colors=MUTED, labelsize=8)
    axes[0][0].set_ylabel(LABELS.get(metric, metric), fontsize=9, color=MUTED)
    better = "upper left" if metric == "task_success_rate" else "lower left"
    fig.suptitle(f"Question rate vs {LABELS.get(metric, metric).lower()} by policy ({better} is better)",
                 fontsize=11, color=TEXT, x=0.01, ha="left")
    fig.tight_layout()
    # Labels go last, once limits and layout are final, so overlap checks are accurate.
    renderer = fig.canvas.get_renderer()
    for ax, summary in zip(axes[0], data.values()):
        groups = defaultdict(list)  # policies that land on the same point share one label
        for name, x, y in points(summary, metric):
            groups[(round(x, 4), round(y, 4))].append(name)
        placed = []  # label boxes already drawn, in display coordinates
        for (x, y), names in sorted(groups.items()):
            ax.scatter([x], [y], s=64, color=MARK, edgecolors="white", linewidths=2, zorder=3)
        for (x, y), names in sorted(groups.items()):
            ha = "right" if x > 0.7 else "left"
            dx = -8 if ha == "right" else 8
            text = ", ".join(names)
            # try above, below, then further out, until the label overlaps no other label
            for dy in (6, -14, 20, -28, 34, -42, 48, -56):
                label = ax.annotate(text, (x, y), xytext=(dx, dy), textcoords="offset points",
                                    ha=ha, fontsize=9, color=TEXT)
                box = label.get_window_extent(renderer).expanded(1.04, 1.25)
                if not any(box.overlaps(b) for b in placed):
                    break
                label.remove()
            else:
                label = ax.annotate(text, (x, y), xytext=(dx, 6), textcoords="offset points",
                                    ha=ha, fontsize=9, color=TEXT)
                box = label.get_window_extent(renderer)
            placed.append(box)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200)
    with out.with_suffix(".csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model_key", "model", "policy", X, metric])
        for key, summary in data.items():
            for name, x, y in points(summary, metric):
                w.writerow([key, summary["meta"]["model"], name, f"{x:.4f}", f"{y:.4f}"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", help="comma-separated model keys (default: every results/<model>)")
    ap.add_argument("--metric", default="wrong_action_rate", choices=sorted(LABELS))
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    data = load(args.models.split(",") if args.models else None)
    out = args.out or RESULTS / f"tradeoff_{args.metric}.png"
    plot(data, args.metric, out)
    print("wrote", out, "and", out.with_suffix(".csv"))


if __name__ == "__main__":
    main()
