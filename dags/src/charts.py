"""Charts written by the DAG into results/."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BLUE = "#2a78d6"
ORANGE = "#eb6834"
INK = "#0b0b0b"
MUTED = "#52514e"
GRID = "#e4e3df"
SURFACE = "#fcfcfb"


def style(ax):
    ax.set_facecolor(SURFACE)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color("#c9c8c2")
    ax.spines["bottom"].set_color("#c9c8c2")
    ax.tick_params(colors=MUTED, length=0)


def plot_k_selection(choice, path):
    table = choice["table"]
    ks = [r["k"] for r in table]
    fig, (ax_sse, ax_sil) = plt.subplots(1, 2, figsize=(11, 4), facecolor=SURFACE)
    for ax, key, title, mark, label in [
        (ax_sse, "sse", "Within-cluster SSE (elbow method)", choice["elbow_k"], "elbow"),
        (ax_sil, "silhouette", "Silhouette score (higher is better)", choice["best_silhouette_k"], "best"),
    ]:
        values = [r[key] for r in table]
        ax.plot(ks, values, color=BLUE, linewidth=2, marker="o", markersize=7, markeredgecolor=SURFACE)
        if mark is not None:
            y = values[ks.index(mark)]
            ax.scatter([mark], [y], s=110, color=ORANGE, edgecolors=SURFACE, linewidths=1.5, zorder=3)
            offset = (10, 8) if key == "sse" else (10, -14)
            ax.annotate(f"{label}: k={mark}", (mark, y), textcoords="offset points", xytext=offset, color=INK, fontsize=9)
        ax.margins(y=0.12)
        ax.set_title(title, loc="left", color=INK, fontsize=11)
        ax.set_xlabel("k (number of segments)", color=MUTED)
        ax.set_xticks(ks)
        style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def plot_segments(profile, path):
    segments = profile["segments"]
    labels = [f"segment {s['segment']}\n{s['history_share']:.0%} of sessions" for s in segments]
    x = np.arange(len(segments))
    width = 0.38
    fig, ax = plt.subplots(figsize=(9, 4.2), facecolor=SURFACE)
    for offset, key, color, name in [(-0.2, "history_purchase_rate", BLUE, "Feb to Oct"), (0.2, "new_purchase_rate", ORANGE, "Nov and Dec")]:
        values = [s[key] or 0 for s in segments]
        bars = ax.bar(x + offset, values, width, color=color, label=name)
        ax.bar_label(bars, labels=[f"{v:.1%}" for v in values], padding=3, color=MUTED, fontsize=9)
    ax.set_xticks(x, labels, color=INK, fontsize=9)
    ax.set_ylabel("Share of sessions with a purchase", color=MUTED)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_ylim(0, max(s["new_purchase_rate"] or 0 for s in segments) * 1.25)
    ax.legend(frameon=False, loc="upper left", labelcolor=INK)
    ax.set_title("Purchase rate by segment", loc="left", color=INK, fontsize=12)
    style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)
