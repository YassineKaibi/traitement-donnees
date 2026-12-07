"""M8: emotion distribution and model performance by register and variety."""
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from . import config  # noqa: E402
from .eda import LABEL_COLORS  # noqa: E402
from .results import read_json, write_json  # noqa: E402
from .splits import load_corpus  # noqa: E402

VARIETY_OF_SOURCE = {s: v["variety"] for s, v in config.SOURCES.items()}


def distribution(df: pd.DataFrame, by: str) -> dict:
    counts = pd.crosstab(df[by], df["label"]).reindex(columns=config.LABELS, fill_value=0)
    shares = counts.div(counts.sum(axis=1), axis=0)
    return {g: {"rows": int(counts.loc[g].sum()),
                "counts": {l: int(counts.loc[g, l]) for l in config.LABELS},
                "shares": {l: float(shares.loc[g, l]) for l in config.LABELS}} for g in counts.index}


def run() -> dict:
    df = load_corpus()
    metrics = read_json(config.RESULTS_DIR / "test_metrics.json")["models"]
    perf = {}
    for model, m in metrics.items():
        perf[model] = {
            "by_variety": {VARIETY_OF_SOURCE[s]: {"source": s, "macro_f1": g["macro_f1"], "accuracy": g["accuracy"],
                                                  "macro_f1_labels": g["macro_f1_labels"], "n": g["n"]}
                           for s, g in m["by_source"].items()},
            "by_register": {r: {"macro_f1": g["macro_f1"], "accuracy": g["accuracy"], "n": g["n"]}
                            for r, g in m["by_register"].items()},
            "shared_label_f1_by_variety": {VARIETY_OF_SOURCE[s]: {l: g["per_class"][l]["f1"]
                                                                  for l in config.SHARED_LABELS}
                                           for s, g in m["by_source"].items()},
        }
    out = {
        "caveat": "shares reflect how each dataset was built and sampled (poem cap, dropped classes), "
                  "not how often emotions are expressed in each variety",
        "variety_of_source": VARIETY_OF_SOURCE,
        "distribution_by_register": distribution(df, "register"),
        "distribution_by_variety": distribution(df, "variety"),
        "test_performance": perf,
        "performance_source": "copied from test_metrics.json (by_source / by_register), not recomputed",
    }
    write_json(config.RESULTS_DIR / "axis3.json", out)
    figure(out)
    return out


VARIETY_COLORS = {"classical_msa": "#8a5a44", "egyptian": "#3b6ea8", "mixed_dialects": "#e0a526"}


def figure(out: dict) -> None:
    varieties = [VARIETY_OF_SOURCE[s] for s in config.SOURCES]
    dist = out["distribution_by_variety"]
    models = [m for m in ("classical", "classical_lr", "camelbert") if m in out["test_performance"]]
    fig, axes = plt.subplots(1, 1 + len(models), figsize=(6.5 + 4.2 * len(models), 4.8),
                             gridspec_kw={"width_ratios": [1.6] + [1] * len(models)})
    ax1 = axes[0]
    left = np.zeros(len(varieties))
    for l in config.LABELS:
        vals = np.array([dist[v]["shares"][l] for v in varieties])
        ax1.barh(varieties, vals, left=left, color=LABEL_COLORS[l], label=l)
        left += vals
    ax1.invert_yaxis()
    ax1.set_xlabel("Share of texts in the corpus")
    ax1.set_title("Emotion mix by variety\n(reflects dataset construction)")
    ax1.legend(ncol=4, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.15), frameon=False)

    x = np.arange(len(config.SHARED_LABELS))
    width = 0.8 / len(varieties)
    for ax, m in zip(axes[1:], models):
        f1 = out["test_performance"][m]["shared_label_f1_by_variety"]
        for k, v in enumerate(varieties):
            ax.bar(x + (k - (len(varieties) - 1) / 2) * width, [f1[v][l] for l in config.SHARED_LABELS], width,
                   color=VARIETY_COLORS[v], label=v)
        ax.set_xticks(x, config.SHARED_LABELS)
        ax.set_ylim(0, 1)
        ax.set_ylabel("Test F1")
        ax.set_title(f"{m}: per-class test F1\nby variety, shared labels")
    axes[1].legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.1), frameon=False, ncol=3)
    fig.tight_layout()
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FIGURES_DIR / "fig10_emotions_by_variety.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    run()
