"""Label-efficiency figure: small multiples (rows = metric, cols = backbone), aligned vs baseline."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.common import OUT

SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1"
SERIES = {"aligned": ("#2a78d6", "o", "Aligned (image–report)"),   # palette slot 1
          "baseline": ("#eb6834", "s", "No alignment (mean-pooled)")}  # palette slot 2
MODELS = [("radimagenet_r50@pm1", "RadImageNet ResNet-50"), ("imagenet_r50", "ImageNet ResNet-50"),
          ("biomedclip_vitb16", "BiomedCLIP ViT-B/16"), ("dinov2_vitb14", "DINOv2 ViT-B/14")]
METRICS = [("llm_auc", "Macro AUC vs LLM labels\n(~4,390 studies)"),
           ("gold_auc", "Macro AUC vs verified labels\n(41 studies)")]


def main():
    d = pd.read_csv(OUT / "results" / "label_efficiency_all.csv")
    g = d.groupby(["model", "input", "fraction"])[["llm_auc", "gold_auc"]].agg(["mean", "std"])
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2, "text.color": INK})
    fig, axes = plt.subplots(2, 4, figsize=(15, 7.2), sharex=True, sharey="row", facecolor=SURFACE)
    for r, (metric, ylabel) in enumerate(METRICS):
        for c, (m, title) in enumerate(MODELS):
            ax = axes[r, c]
            ax.set_facecolor(SURFACE)
            ax.grid(True, axis="y", color=GRID, linewidth=1, linestyle="-")
            ax.set_axisbelow(True)
            for s in ["top", "right"]:
                ax.spines[s].set_visible(False)
            for kind, (color, marker, label) in SERIES.items():
                x = g.loc[(m, kind)]
                fr = x.index.values * 100
                mean, std = x[(metric, "mean")].values, x[(metric, "std")].fillna(0).values
                ax.fill_between(fr, mean - std, mean + std, color=color, alpha=0.10, linewidth=0)
                ax.plot(fr, mean, color=color, linewidth=2, marker=marker, markersize=6,
                        markeredgecolor=SURFACE, markeredgewidth=1.5, solid_capstyle="round", label=label)
            ax.set_xscale("log")
            ax.minorticks_off()
            ax.set_xticks([1, 2, 5, 10, 25, 100])
            ax.set_xticklabels(["1", "2", "5", "10", "25", "100"])
            if r == 0:
                ax.set_title(title, fontsize=11, color=INK, pad=8)
            if r == 1:
                ax.set_xlabel("Labelled training studies (%)")
            if c == 0:
                ax.set_ylabel(ylabel)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.99), fontsize=10.5)
    fig.suptitle("Image–report alignment helps most when labels are scarce", y=1.04, fontsize=13, color=INK)
    fig.text(0.5, -0.02, "Linear probe on frozen features, 5-fold out-of-fold predictions; "
             "shaded band = ±1 SD over 3 random label subsets.", ha="center", color=INK2, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out = OUT / "results" / "label_efficiency.png"
    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor=SURFACE)
    print(out)


if __name__ == "__main__":
    main()
