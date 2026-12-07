"""M6: explain the interpretable LogisticRegression: top word features per class, explained examples."""
import arabic_reshaper
import joblib
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from . import config  # noqa: E402
from .arabic import MENTION  # noqa: E402
from bidi.algorithm import get_display  # noqa: E402

from .eda import LABEL_COLORS  # noqa: E402
from .evaluate import predictions_file  # noqa: E402
from .features import apply_variants  # noqa: E402
from .results import read_csv, write_json  # noqa: E402
from .splits import load_corpus  # noqa: E402

TOP_N = 15
# DejaVu Sans has no glyph for the single-codepoint Allah ligature (U+FDF2) that the default reshaper emits.
_reshaper = arabic_reshaper.ArabicReshaper(configuration={"ARABIC LIGATURE ALLAH": False})


def _ar(text: str) -> str:
    return get_display(_reshaper.reshape(text))


def class_coefs(bundle: dict) -> dict:
    clf = bundle["clf"]
    return {label: clf.coef_[i] for i, label in enumerate(clf.classes_)}


def contributions(bundle: dict, df: pd.DataFrame, label: str, top: int = 5, block: str | None = None) -> list:
    """Top features pushing one row toward `label`: coefficient x feature value."""
    feat = bundle["featurizer"]
    x = feat.transform(apply_variants(df, bundle["config"].get("variants", []))).tocsr()
    coef = class_coefs(bundle)[label]
    names, blocks = feat.feature_names(), feat.feature_blocks()
    idx = x.indices
    if block:
        idx = idx[blocks[idx] == block]
    contrib = coef[idx] * x[0, idx].toarray().ravel()
    order = np.argsort(-contrib, kind="stable")[:top]
    return [{"feature": str(names[idx[i]]), "block": str(blocks[idx[i]]), "contribution": float(contrib[i])}
            for i in order if contrib[i] > 0]


def top_features(bundle: dict) -> dict:
    feat = bundle["featurizer"]
    words = feat.feature_names()[feat.block_slice("word")]
    out = {}
    for label in config.LABELS:
        coef = class_coefs(bundle)[label][feat.block_slice("word")]
        order = np.argsort(-coef, kind="stable")[:TOP_N]
        out[label] = [{"feature": str(words[i]), "coef": float(coef[i])} for i in order]
    return out


def figure(top: dict) -> None:
    fig, axes = plt.subplots(2, 4, figsize=(17, 9))
    for ax, label in zip(axes.flat, config.LABELS):
        items = top[label][::-1]
        ax.barh([_ar(i["feature"]) for i in items], [i["coef"] for i in items], color=LABEL_COLORS[label])
        ax.set_title(label)
        ax.set_xlabel("coefficient")
    axes.flat[-1].axis("off")
    fig.suptitle(f"Interpretable LR: top {TOP_N} word features per class (word block only)")
    fig.tight_layout()
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FIGURES_DIR / "fig09_top_features.png", bbox_inches="tight")
    plt.close(fig)


def examples(bundle: dict) -> list:
    df = load_corpus()
    test = df[df["split"] == "test"]
    model = "classical_lr" if predictions_file("classical_lr").exists() else "classical"
    preds = read_csv(predictions_file(model))[["uid", "pred"]]
    test = test.merge(preds, on="uid")
    out = []
    for label in config.LABELS:
        gold = test[test["label"] == label]
        for kind, rows in (("correct", gold[gold["pred"] == label]), ("wrong", gold[gold["pred"] != label])):
            row = rows.sample(1, random_state=config.SEED)
            r = row.iloc[0]
            out.append({
                "uid": r["uid"], "source": r["source"], "kind": kind, "gold": label, "pred": r["pred"],
                # user handles are masked: the examples are published in the report
                "text": MENTION.sub("@user", r["text_raw"])[:200], "text_truncated": len(r["text_raw"]) > 200,
                "top_features_for_pred": contributions(bundle, row, r["pred"]),
                "top_word_features_for_pred": contributions(bundle, row, r["pred"], block="word"),
            })
    return out


def run() -> dict:
    bundle = joblib.load(config.CLASSICAL_LR_MODEL)
    top = top_features(bundle)
    write_json(config.RESULTS_DIR / "top_features.json", {"model": "classical_lr", "config": bundle["config"],
                                                         "block": "word", "top_n": TOP_N, "by_class": top})
    figure(top)
    ex = examples(bundle)
    write_json(config.RESULTS_DIR / "explained_examples.json", {
        "model": "classical_lr", "selection": "per gold class, one correct and one wrong test row, "
                                              "pandas sample(random_state=42); @handles masked",
        "contribution": "coefficient of the predicted class x TF-IDF value", "examples": ex})
    return {"top": top, "examples": ex}


if __name__ == "__main__":
    r = run()
    for l, items in r["top"].items():
        print(l, " ".join(i["feature"] for i in items))
