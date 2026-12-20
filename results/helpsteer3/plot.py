"""Run python plot.py to regenerate comparison.png from metrics.csv.

HelpSteer3 original RNG runs, 1,000 steps of 16 preference pairs. Panel (a)
averages the probabilities used in each 10-step window for seed 43.
Panels (b) and (c) show means over seeds 42–44. Error bars in (b)
show one population SD. Accuracy uses logged full validation evaluations.
At step 500 we use the original evaluation before resuming training.
DUCB ran on RTX 4090 through step 500 and A100 thereafter.
Each seed's minimum is taken before averaging across seeds.
"""

import csv
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parent
LABELS = ("Code", "Multilingual", "STEM")
COLORS = ("#1B9E77", "#D95F02", "#8073AC")
SAMPLERS = ("uniform", "ducb")
SEEDS = (42, 43, 44)
BINS = np.arange(10, 1001, 10)
STEPS = np.arange(100, 1001, 100)


def load_metrics():
    """Index the three source values by metric, sampler, seed and step."""
    rows = {}
    with (ROOT / "metrics.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            key = row["metric"], row["sampler"], int(row["seed"]), int(row["step"])
            values = np.array([float(row[label.lower()]) for label in LABELS])
            if key in rows or not np.isfinite(values).all() or (values < 0).any():
                raise ValueError(f"Invalid or duplicate row for {key}")
            if row["metric"] == "pairs":
                if values.sum() != 16000:
                    raise ValueError(f"Expected 16,000 pairs for {key}")
                values /= 16000
            elif (values > 1).any():
                raise ValueError(f"Expected proportions for {key}")
            rows[key] = 100 * values

    def series(metric, sampler, steps):
        return np.array([[rows[metric, sampler, seed, t] for t in steps] for seed in SEEDS])

    weights = np.array([rows["weight", "ducb", 43, t] for t in BINS])
    if not np.allclose(weights.sum(axis=1), 100):
        raise ValueError("Sampling weights must sum to 100%")
    shares = {m: series("pairs", m, [1000])[:, 0] for m in SAMPLERS}
    # Find the worst source within each seed before averaging across seeds.
    worst = {m: series("accuracy", m, STEPS).min(axis=2) for m in SAMPLERS}
    return weights, shares, worst


def draw_weights(ax, weights):
    bottom = np.zeros(len(BINS))
    bars = []
    for heights, color, label in zip(weights.T, COLORS, LABELS):
        bars.append(ax.bar(BINS - 5, heights, width=9, bottom=bottom, color=color,
                           alpha=.78, linewidth=0, label=label))
        bottom += heights
    baseline = ax.axhline(100 / 3, color=".2", ls="--", lw=1, label="Uniform")
    ax.axhline(200 / 3, color=".2", ls="--", lw=1)
    ax.set(xlim=(0, 1000), ylim=(0, 100), yticks=[0, 25, 50, 75, 100], xlabel="Step")
    return [*bars, baseline]


def draw_shares(ax, shares):
    x = np.arange(len(LABELS))
    bars = []
    for m, offset, color in zip(SAMPLERS, (-.185, .185), COLORS):
        avg = shares[m].mean(axis=0)
        sd = shares[m].std(axis=0, ddof=0)
        group = ax.bar(x + offset, avg, yerr=sd, width=.34, capsize=4, color=color,
                       alpha=.84, label="Uniform ± 1 SD" if m == "uniform" else "DUCB ± 1 SD",
                       error_kw={"ecolor": ".25", "lw": 1.3})
        ax.bar_label(group, fmt="%.1f", padding=3, fontsize=10)
        bars.append(group)
    ax.set_xticks(x, LABELS)
    ax.set_ylim(0, 45)
    return bars


def draw_accuracy(ax, worst):
    lines = []
    for m, marker, color in zip(SAMPLERS, ("o", "s"), COLORS):
        avg = worst[m].mean(axis=0)
        line, = ax.plot(STEPS, avg, color=color, marker=marker, lw=2, ms=5.5,
                        markeredgecolor="white", markeredgewidth=.8,
                        label=m.title() if m == "uniform" else "DUCB")
        ax.annotate(f"{avg[-1]:.2f}%", (STEPS[-1], avg[-1]),
                    xytext=(-5, -13 if m == "uniform" else 6),
                    textcoords="offset points", ha="right", fontsize=10, color=color)
        lines.append(line)
    ax.set(xticks=[100, 200, 400, 600, 800, 1000], xlabel="Step")
    ax.margins(x=.06, y=.16)
    return lines


def main():
    weights, shares, worst = load_metrics()
    plt.style.use("default")
    plt.rcParams.update({"font.family": "STIXGeneral", "font.size": 12})
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.70))
    fig.subplots_adjust(left=.053, right=.986, top=.847, bottom=.256, wspace=.28)
    panels = [
        ("(a) DUCB sampling weights", draw_weights(axes[0], weights)),
        ("(b) Share of sampled pairs", draw_shares(axes[1], shares)),
        ("(c) Minimum preference accuracy", draw_accuracy(axes[2], worst)),
    ]
    for ax, (caption, handles) in zip(axes, panels):
        ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        ax.tick_params(direction="out", length=3)
        ax.set_axisbelow(True)
        ax.grid(axis="y", lw=.5, color=".90")
        ax.text(.5, -.29, caption, transform=ax.transAxes, ha="center", va="top", fontsize=12.5)
        ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, 1.01),
                  ncol=len(handles), frameon=False, fontsize=9.5 if len(handles) == 4 else 10.5,
                  columnspacing=.85, handlelength=1.35, handletextpad=.4)
    fig.savefig(ROOT / "comparison.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
