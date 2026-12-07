"""M5: shortcut diagnostics: register/source classifiers, leave-one-source-out, Olympics topic."""
import matplotlib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from . import config  # noqa: E402
from .eda import OLYMPICS  # noqa: E402
from .metrics import evaluate  # noqa: E402
from .results import read_csv, read_json, write_json  # noqa: E402
from .train_classical import build  # noqa: E402
from .splits import load_corpus  # noqa: E402

SOURCES = list(config.SOURCES)


def _fit_predict(cfg: dict, train: pd.DataFrame, test: pd.DataFrame, target: str) -> np.ndarray:
    _, X, (Xt,) = build(train, [test], cfg)
    clf = LogisticRegression(max_iter=3000, class_weight="balanced", random_state=config.SEED, **cfg["params"])
    return clf.fit(X, train[target]).predict(Xt)


def is_olympics(df: pd.DataFrame) -> pd.Series:
    return df["source"].eq("etda") & df["text_norm"].str.contains(OLYMPICS, regex=True)


def olympics_neutral_rates(preds: pd.DataFrame) -> dict:
    """Neutral-prediction rate on emotional ETDA tweets, Olympics vs not. Needs source, label, pred, olympics."""
    etda_emotional = preds[preds["source"].eq("etda") & preds["label"].ne("neutral")]
    rates = {}
    for name, group in (("olympics", etda_emotional[etda_emotional["olympics"]]),
                        ("non_olympics", etda_emotional[~etda_emotional["olympics"]])):
        n_neutral = int(group["pred"].eq("neutral").sum())
        rates[name] = {"rows": len(group), "predicted_neutral": n_neutral, "neutral_rate": n_neutral / len(group)}
    return rates


def run() -> dict:
    cfg = read_json(config.RESULTS_DIR / "ablations_val.json")["shortcut_lr_config"]
    df = load_corpus()
    df["olympics"] = is_olympics(df)
    train, val, test = (df[df["split"] == s] for s in config.SPLITS)
    shared = df[df["label"].isin(config.SHARED_LABELS)]
    shared_train = train[train["label"].isin(config.SHARED_LABELS)]

    jobs = {
        "register": (train, val, "register"),
        "source": (train, val, "source"),
        "in_domain_shared": (shared_train, val[val["label"].isin(config.SHARED_LABELS)], "label"),
        **{f"loso_{s}": (shared[shared["source"] != s], shared[shared["source"] == s], "label") for s in SOURCES},
        "olympics_normal": (train, test[~test["olympics"]], "label"),
        "olympics_removed": (train[~train["olympics"]], test[~test["olympics"]], "label"),
    }
    preds = dict(zip(jobs, Parallel(n_jobs=4)(delayed(_fit_predict)(cfg, *j) for j in jobs.values())))

    out = {"config": cfg, "note": "register/source/in-domain tests: trained on train, scored on validation"}
    for target in ("register", "source"):
        y = val[target].to_numpy()
        labels = sorted(set(y))
        out[f"{target}_classifier"] = {
            "macro_f1": float(f1_score(y, preds[target], average="macro")),
            "accuracy": float((y == preds[target]).mean()),
            "labels": labels,
            "confusion_matrix": confusion_matrix(y, preds[target], labels=labels).tolist(),
        }

    in_dom_rows = jobs["in_domain_shared"][1]
    loso = {}
    for s in SOURCES:
        held = jobs[f"loso_{s}"][1]
        mask = in_dom_rows["source"].eq(s).to_numpy()
        f_loso = f1_score(held["label"], preds[f"loso_{s}"], labels=config.SHARED_LABELS, average="macro")
        f_in = f1_score(in_dom_rows["label"][mask], preds["in_domain_shared"][mask], labels=config.SHARED_LABELS,
                        average="macro")
        loso[s] = {"train_rows": len(jobs[f"loso_{s}"][0]), "test_rows": len(held),
                   "test_label_counts": held["label"].value_counts().to_dict(),
                   "loso_macro_f1": float(f_loso),
                   "in_domain_rows": int(mask.sum()), "in_domain_macro_f1": float(f_in),
                   "gap": float(f_in - f_loso)}
    out["leave_one_source_out"] = {
        "labels": config.SHARED_LABELS,
        "loso": "train on the other two sources (all splits), test on every row of the held-out source",
        "in_domain": f"train on the train split ({len(jobs['in_domain_shared'][0])} rows, all sources), "
                     "test on the validation rows of the source",
        "by_source": loso,
    }

    preds_test = read_csv(config.RESULTS_DIR / "test_predictions_classical.csv").merge(
        test[["uid", "olympics"]], on="uid")
    rates = olympics_neutral_rates(preds_test)
    etda_all = df[df["source"].eq("etda")]
    out["olympics_neutral_rate"] = {
        "model": "classical (final), test predictions",
        "subset": "ETDA test tweets whose gold label is not neutral",
        **rates,
        "rate_ratio": (rates["olympics"]["neutral_rate"] / rates["non_olympics"]["neutral_rate"]
                       if rates["non_olympics"]["neutral_rate"] else None),
        "etda_olympics_share_by_label": etda_all.groupby("label")["olympics"].mean().to_dict(),
        "etda_olympics_rows": int(etda_all["olympics"].sum()),
    }

    eval_rows = jobs["olympics_normal"][1]
    ablation = {"train_rows_normal": len(train), "train_rows_removed": int((~train["olympics"]).sum()),
                "olympics_train_rows_removed": int(train["olympics"].sum()),
                "neutral_train_rows_normal": int(train["label"].eq("neutral").sum()),
                "neutral_train_rows_removed": int((train["label"].eq("neutral") & ~train["olympics"]).sum()),
                "test_rows": len(eval_rows), "olympics_test_rows_excluded": int(test["olympics"].sum()),
                "neutral_test_rows_left": int(eval_rows["label"].eq("neutral").sum()),
                "neutral_test_rows_left_by_source": eval_rows.loc[eval_rows["label"].eq("neutral"), "source"]
                .value_counts().to_dict()}
    for name in ("normal", "removed"):
        m = evaluate(eval_rows["label"], preds[f"olympics_{name}"], eval_rows["source"])
        ablation[name] = {"macro_f1": m["macro_f1"], "accuracy": m["accuracy"],
                          "neutral_recall": m["per_class"]["neutral"]["recall"],
                          "neutral_f1": m["per_class"]["neutral"]["f1"],
                          "etda_macro_f1": m["by_source"]["etda"]["macro_f1"],
                          "etda_neutral_recall": m["by_source"]["etda"]["per_class"]["neutral"]["recall"]}
    ablation["neutral_recall_drop"] = ablation["normal"]["neutral_recall"] - ablation["removed"]["neutral_recall"]
    ablation["macro_f1_drop"] = ablation["normal"]["macro_f1"] - ablation["removed"]["macro_f1"]
    out["olympics_ablation"] = {
        "models": "selected features + LogisticRegression trained on the train split, with (normal) and "
                  "without (removed) ETDA Olympics tweets; scored on test rows that are not ETDA Olympics tweets",
        **ablation}
    write_json(config.RESULTS_DIR / "shortcuts.json", out)
    source_figure(out["source_classifier"])
    return out


def source_figure(res: dict) -> None:
    cm = np.asarray(res["confusion_matrix"], dtype=float)
    share = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(4.8, 4))
    ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(res["labels"])), res["labels"])
    ax.set_yticks(range(len(res["labels"])), res["labels"])
    for i in range(len(cm)):
        for j in range(len(cm)):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center", color="white" if share[i, j] > 0.6 else "black")
    ax.set_xlabel("Predicted source")
    ax.set_ylabel("True source")
    ax.set_title(f"Source classifier on validation\n(macro-F1 {res['macro_f1']:.3f})")
    fig.tight_layout()
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FIGURES_DIR / "fig08_source_confusion.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    r = run()
    print({k: r[k] for k in ("leave_one_source_out", "olympics_neutral_rate")})
