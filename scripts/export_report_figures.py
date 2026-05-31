#!/usr/bin/env python3
"""Export matplotlib versions of PGFPlots figures in DeepLearningProjectReport.tex for README."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parents[1] / "docs" / "images"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 10,
    "axes.labelsize": 11,
    "legend.fontsize": 9,
    "figure.dpi": 150,
})


def fig_split3_composition() -> None:
    clients = ["C1", "C2", "C3", "C4", "C5"]
    healthy = [244, 5434, 52, 9775, 2003]
    diseased = [47, 10741, 976, 0, 5744]
    x = np.arange(len(clients))
    w = 0.55
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    ax.bar(x, healthy, w, label=r"Healthy ($\alpha=0.5$)", color="black", edgecolor="black")
    ax.bar(
        x, diseased, w, bottom=healthy, label=r"Diseased ($\alpha=0.5$)",
        facecolor="white", edgecolor="black", hatch="///",
    )
    ax.set_xticks(x, clients)
    ax.set_ylabel("Samples")
    ax.set_xlabel("Client")
    ax.legend(loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.12))
    ax.grid(axis="y", alpha=0.35)
    ax.set_title("Split-3 (Dirichlet $\\alpha=0.5$) client composition")
    fig.tight_layout()
    fig.savefig(OUT / "split3_client_composition.png", bbox_inches="tight")
    plt.close(fig)


def fig_accuracy_trend() -> None:
    splits = ["Central", "S1", "S2", "S3"]
    x = np.arange(4)
    series = {
        "Scratch": [95.84, 91.74, 88.25, 88.76],
        "Fed-MAE": [99.07, 98.57, 98.23, 98.30],
        "ImageNet MAE": [99.03, 97.98, 94.19, 95.34],
        "ImageNet BEiT": [97.37, 89.91, 78.78, 80.64],
    }
    markers = ["o", "s", "^", "D"]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for (name, y), m in zip(series.items(), markers):
        ax.plot(x, y, marker=m, linewidth=2, label=name)
        for xi, yi in zip(x, y):
            ax.annotate(f"{yi:.2f}", (xi, yi), textcoords="offset points", xytext=(0, 6),
                        ha="center", fontsize=7)
    ax.set_xticks(x, splits)
    ax.set_ylabel("Accuracy (%)")
    ax.set_xlabel("Split")
    ax.set_ylim(75, 100)
    ax.legend(loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.14))
    ax.grid(True, alpha=0.35)
    ax.set_title("Test accuracy vs. federated heterogeneity")
    fig.tight_layout()
    fig.savefig(OUT / "accuracy_vs_heterogeneity.png", bbox_inches="tight")
    plt.close(fig)


def fig_per_class_recall() -> None:
    labels = ["Scratch\nS2", "Fed-MAE\nS2", "Scratch\nS3", "Fed-MAE\nS3"]
    recall_c0 = [96.94, 97.97, 93.28, 97.97]
    recall_c1 = [79.55, 98.49, 84.24, 98.63]
    x = np.arange(len(labels))
    w = 0.35
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.bar(x - w / 2, recall_c0, w, label="Recall C0 (diseased)",
           facecolor="white", edgecolor="black", hatch="///")
    ax.bar(x + w / 2, recall_c1, w, label="Recall C1 (healthy)", color="black", edgecolor="black")
    ax.set_xticks(x, labels)
    ax.set_ylabel("Recall (%)")
    ax.set_ylim(70, 100)
    ax.legend(loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.1))
    ax.grid(axis="y", alpha=0.35)
    ax.set_title("Per-class recall on challenging federated splits")
    fig.tight_layout()
    fig.savefig(OUT / "per_class_recall_splits.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    fig_split3_composition()
    fig_accuracy_trend()
    fig_per_class_recall()
    print("Wrote figures to", OUT)
