"""P9: figures (PDF, fixed metadata for byte-identical reruns)."""
import os
import shutil

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from common import RESULTS, ROOT  # noqa: E402

FIG = os.path.join(RESULTS, "figures")
LATEX = os.path.join(ROOT, "latex", "figures")
META = {"CreationDate": None, "Creator": None, "Producer": None}
plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42, "svg.hashsalt": "t21"})


def save(fig, name):
    os.makedirs(FIG, exist_ok=True)
    os.makedirs(LATEX, exist_ok=True)
    p = os.path.join(FIG, name)
    fig.savefig(p, metadata=META, bbox_inches="tight")
    plt.close(fig)
    shutil.copyfile(p, os.path.join(LATEX, name))


def fig_uninformative():
    d = pd.read_csv(os.path.join(RESULTS, "rq1_by_year_source.csv"))
    fig, ax = plt.subplots(figsize=(3.4, 2.1))
    for s, g in d.groupby("source"):
        g = g[g["reports"] >= 100]
        ax.plot(g["year"], 100 * g["uninformative_share"], marker="o", ms=2.5, lw=1, label=s)
    ax.set_xticks(range(2010, 2026, 3))
    ax.set_xlabel("Incident year")
    ax.set_ylabel("Uninformative narrative (%)")
    ax.legend(frameon=False, title="Submission source", fontsize=7, title_fontsize=7)
    ax.grid(alpha=0.3, lw=0.5)
    save(fig, "fig_uninformative_by_year.pdf")


def fig_confusion():
    d = pd.read_csv(os.path.join(RESULTS, "rq2_confusion_rownorm.csv")).set_index("coded_first")
    fig, ax = plt.subplots(figsize=(3.4, 3.0))
    im = ax.imshow(d.values, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(d.columns)), d.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(d.index)), d.index)
    for i in range(d.shape[0]):
        for j in range(d.shape[1]):
            v = d.values[i, j]
            ax.text(j, i, f"{100 * v:.0f}", ha="center", va="center", fontsize=6,
                    color="white" if v > 0.5 else "black")
    ax.set_xlabel("Narrative-only prediction (top 1)")
    ax.set_ylabel("First-listed coded class")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    save(fig, "fig_confusion.pdf")


if __name__ == "__main__":
    fig_uninformative()
    fig_confusion()
