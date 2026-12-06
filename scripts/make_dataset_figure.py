"""Render the real prepared dataset counts for the experiment report."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stats", type=Path, default=ROOT / "data/road_damage/stats.json")
    parser.add_argument("--output", type=Path, default=ROOT / "docs/figures/data_distribution.png")
    args = parser.parse_args()
    stats = json.loads(args.stats.read_text(encoding="utf-8"))
    splits = list(stats["splits"])
    codes = ["D00", "D10", "D20", "D40"]
    colors = ["#0284c7", "#7c3aed", "#d97706", "#e11d48"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.7), layout="constrained")
    x = np.arange(len(splits))
    bottom = np.zeros(len(splits))
    for code, color in zip(codes, colors):
        counts = np.array([stats["splits"][split]["boxes"][code] for split in splits])
        axes[0].bar(x, counts, bottom=bottom, label=code, color=color, width=0.6)
        bottom += counts
    for index, value in enumerate(bottom):
        axes[0].text(index, value + 60, f"{int(value):,}", ha="center", fontsize=10)
    axes[0].set(xticks=x, xticklabels=splits, ylabel="Number of bounding boxes",
                title="Four target classes by split", ylim=(0, max(bottom) * 1.12))
    axes[0].legend(ncol=4, loc="upper right", frameon=False)
    width = 0.35
    negative = np.array([stats["splits"][split]["negative_images"] for split in splits])
    total = np.array([stats["splits"][split]["images"] for split in splits])
    for offset, values, label, color in [(-width / 2, total - negative, "With target boxes", "#0f766e"),
                                          (width / 2, negative, "Without target boxes", "#94a3b8")]:
        bars = axes[1].bar(x + offset, values, width=width, label=label, color=color)
        axes[1].bar_label(bars, padding=3, fontsize=9)
    axes[1].set(xticks=x, xticklabels=splits, ylabel="Number of images",
                title="Images with / without the four target classes", ylim=(0, max(negative) * 1.22))
    axes[1].legend(frameon=False, fontsize=9)
    for axis in axes:
        axis.spines[["top", "right"]].set_visible(False)
        axis.set_axisbelow(True)
        axis.grid(axis="y", alpha=0.18)
    fig.suptitle("RDD2022 India — actual prepared split (seed 42)", fontsize=14)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=180)
    plt.close(fig)
    print(args.output)


if __name__ == "__main__":
    main()
