"""M4: test-set evaluation of the final models, confusion matrices and side sets."""
import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from . import config  # noqa: E402
from .features import add_text_columns  # noqa: E402
from .metrics import by_group, evaluate  # noqa: E402,F401  (evaluate is the shared metrics function)
from .shortcuts import is_olympics, olympics_neutral_rates  # noqa: E402
from .results import read_csv, read_json, write_csv, write_json  # noqa: E402
from .splits import load_corpus, uid_hash  # noqa: E402
from .train_classical import predict_bundle  # noqa: E402

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "figure.dpi": 150})
MODEL_TITLES = {"majority": "Majority class", "classical": "Final classical", "classical_lr": "Interpretable LR",
                "camelbert": "CAMeLBERT-Mix"}


def predictions_file(model: str):
    return config.RESULTS_DIR / f"test_predictions_{model}.csv"


def _describe(cfg: dict) -> str:
    params = ", ".join(f"{k}={v}" for k, v in cfg["params"].items())
    extra = "".join([f" + {v}" for v in cfg.get("variants", [])] + [" + emojis" if cfg.get("emojis") else ""])
    return f"{cfg['model']}({params}) on {cfg['features']}{extra}, trained on {cfg['trained_on']}"


def classical_predictions(test: pd.DataFrame, trainval: pd.DataFrame) -> tuple[dict, dict]:
    preds, desc = {}, {}
    majority = DummyClassifier(strategy="most_frequent").fit(trainval[["uid"]], trainval["label"])
    preds["majority"] = majority.predict(test[["uid"]])
    desc["majority"] = f"always predicts '{preds['majority'][0]}' (most frequent in train+validation)"
    bundles = {"classical": joblib.load(config.CLASSICAL_MODEL), "classical_lr": joblib.load(config.CLASSICAL_LR_MODEL)}
    for name, bundle in bundles.items():
        if name == "classical_lr" and bundle["config"] == bundles["classical"]["config"]:
            continue  # identical to the main model
        preds[name] = predict_bundle(bundle, test)
        desc[name] = _describe(bundle["config"])
    return preds, desc


def transformer_predictions(test: pd.DataFrame) -> tuple[np.ndarray | None, dict]:
    if not (config.TRANSFORMER_PREDICTIONS.exists() and config.TRANSFORMER_REPORT.exists()):
        return None, {"status": "pending Colab run",
                      "missing": [p.name for p in (config.TRANSFORMER_PREDICTIONS, config.TRANSFORMER_REPORT)
                                  if not p.exists()]}
    pred = read_csv(config.TRANSFORMER_PREDICTIONS)
    if set(pred["uid"]) != set(test["uid"]) or len(pred) != len(test):
        return None, {"status": "not evaluated: prediction uids do not match the local test split",
                      "local_test_uid_sha256": uid_hash(test["uid"]), "file_uid_sha256": uid_hash(pred["uid"])}
    aligned = test[["uid"]].merge(pred[["uid", "pred"]], on="uid", how="left")
    return aligned["pred"].to_numpy(), {"status": "evaluated"}


def _confusion_panel(ax, cm: np.ndarray, rows: list, cols: list, title: str) -> None:
    cm = np.asarray(cm, dtype=float)
    share = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(cols)), cols, rotation=45, ha="right")
    ax.set_yticks(range(len(rows)), rows)
    for i in range(len(rows)):
        for j in range(len(cols)):
            if cm[i, j]:
                ax.text(j, i, int(cm[i, j]), ha="center", va="center", fontsize=8,
                        color="white" if share[i, j] > 0.6 else "black")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Gold")
    ax.set_title(title)


def confusion_figures(metrics: dict) -> None:
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    models = [m for m in ("classical", "classical_lr", "camelbert") if m in metrics]
    fig, axes = plt.subplots(1, len(models), figsize=(5.2 * len(models), 4.8), squeeze=False)
    for ax, m in zip(axes[0], models):
        _confusion_panel(ax, metrics[m]["confusion_matrix"], config.LABELS, config.LABELS,
                         f"{MODEL_TITLES[m]} (macro-F1 {metrics[m]['macro_f1']:.3f})")
    fig.suptitle("Test confusion matrices (counts; color = row share)")
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "fig06_confusion_global.png", bbox_inches="tight")
    plt.close(fig)

    by_source = metrics["classical"]["by_source"]
    sources = [s for s in config.SOURCES if s in by_source]
    fig, axes = plt.subplots(1, len(sources), figsize=(5 * len(sources), 4.4))
    for ax, s in zip(axes, sources):
        cm = np.asarray(by_source[s]["confusion_matrix"])
        rows = [i for i, l in enumerate(config.LABELS) if l in by_source[s]["gold_labels"]]
        _confusion_panel(ax, cm[rows], [config.LABELS[i] for i in rows], config.LABELS,
                         f"{s} (n={by_source[s]['n']})")
    fig.suptitle("Final classical model: test confusion matrices by source")
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "fig07_confusion_by_source.png", bbox_inches="tight")
    plt.close(fig)


def side_sets(trainval: pd.DataFrame) -> dict:
    bundle = joblib.load(config.CLASSICAL_MODEL)

    reserve = pd.read_csv(config.POEMS_RESERVE_FILE)
    for col in ("text_raw", "text_norm", "text_nostop", "emojis"):
        reserve[col] = reserve[col].fillna("")
    r_pred = predict_bundle(bundle, reserve)
    r_metrics = by_group(reserve["label"], r_pred, np.full(len(reserve), "poems_reserve"))["poems_reserve"]
    r_metrics["pred_distribution"] = {l: int((r_pred == l).sum()) for l in config.LABELS}

    mixed = add_text_columns(pd.read_csv(config.SEMEVAL_MIXED_FILE))
    m_pred = predict_bundle(bundle, mixed)
    gold_sets = mixed["label_raw"].str.split("+").map(
        lambda names: {config.LABEL_MAP["semeval"][n] for n in names if n in config.LABEL_MAP["semeval"]})
    hits = np.array([p in g for p, g in zip(m_pred, gold_sets)])
    prior = trainval["label"].value_counts(normalize=True)
    random_hit = gold_sets.map(lambda g: sum(prior.get(l, 0.0) for l in g))
    return {
        "model": "classical",
        "poems_reserve": {"rows": len(reserve), "gold_distribution": reserve["label"].value_counts().to_dict(),
                          **r_metrics},
        "semeval_mixed": {
            "rows": len(mixed),
            "target_labels_per_tweet": gold_sets.map(len).value_counts().sort_index().to_dict(),
            "gold_label_occurrences": {l: int(gold_sets.map(lambda g: l in g).sum()) for l in config.LABELS},
            "hit_count": int(hits.sum()),
            "hit_rate": float(hits.mean()),
            "random_weighted_hit_rate": float(random_hit.mean()),
            "random_weighted_definition": "expected hit rate of a guess drawn from the train+validation "
                                          "label frequencies (the final model's training data)",
            "train_label_frequencies": {l: float(prior[l]) for l in config.LABELS},
            "pred_distribution": {l: int((m_pred == l).sum()) for l in config.LABELS},
            "hit_rate_by_pred": {l: float(hits[m_pred == l].mean()) for l in config.LABELS if (m_pred == l).any()},
        },
    }


def run() -> dict:
    df = load_corpus()
    test, trainval = df[df["split"] == "test"], df[df["split"] != "test"]
    preds, desc = classical_predictions(test, trainval)
    cam_pred, cam_status = transformer_predictions(test)
    if cam_pred is not None:
        preds["camelbert"] = cam_pred
        cam = read_json(config.TRANSFORMER_REPORT)
        desc["camelbert"] = (f"{config.TRANSFORMER['model_name']} fine-tuned on train, epoch {cam.get('kept_epoch')} "
                             "kept by validation macro-F1")

    metrics = {}
    for name, pred in preds.items():
        if name != "camelbert":
            write_csv(pd.DataFrame({"uid": test["uid"], "source": test["source"], "label": test["label"],
                                    "pred": pred}), predictions_file(name))
        metrics[name] = evaluate(test["label"], pred, test["source"])
        metrics[name]["by_register"] = by_group(test["label"], pred, test["register"])
    confusion_figures(metrics)

    usage = ["majority: test predicted once by src.evaluate",
             "classical, classical_lr: final models refit on train+validation, test predicted only by src.evaluate",
             "shortcut diagnostics (src.shortcuts): reuse classical test predictions; Olympics ablation trains two "
             "diagnostic models on train and scores them on non-Olympics test rows"]
    if cam_pred is not None:
        usage.append("camelbert: test predicted once by src.train_transformer at the kept epoch")
    write_json(config.RESULTS_DIR / "test_metrics.json", {
        "n_test": len(test),
        "models": metrics,
        "model_descriptions": desc,
        "camelbert": cam_status,
        "per_source_excluded_labels": config.PER_SOURCE_EXCLUDED_LABELS,
        "test_set_usage": usage,
        "published_references": config.PUBLISHED_REFERENCES,
        # Same diagnostic as shortcuts.json (olympics_neutral_rate), for every model with test predictions.
        "olympics_neutral_rate_by_model": {
            name: olympics_neutral_rates(test.assign(pred=pred, olympics=is_olympics(test)))
            for name, pred in preds.items() if name != "majority"},
    })
    write_json(config.RESULTS_DIR / "side_sets.json", side_sets(trainval))
    return metrics


if __name__ == "__main__":
    from . import axis3, report

    m = run()
    print({k: round(v["macro_f1"], 3) for k, v in m.items()})
    axis3.run()
    report.run()
