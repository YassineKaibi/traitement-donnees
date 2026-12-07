"""The single metrics function used for every model (classical and transformer), on any split."""
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

from . import config


def _group_metrics(y_true: np.ndarray, y_pred: np.ndarray, excluded=()) -> dict:
    present = [l for l in config.LABELS if l in set(y_true)]
    measured = [l for l in present if l not in excluded]
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=measured, zero_division=0)
    outside = ~np.isin(y_pred, present)
    return {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=measured, average="macro", zero_division=0)),
        "macro_f1_labels": measured,
        "excluded_labels_support": {l: int((y_true == l).sum()) for l in present if l in excluded},
        "per_class": {l: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]), "support": int(s[i])}
                      for i, l in enumerate(measured)},
        "gold_labels": present,
        "outside_gold_labels_count": int(outside.sum()),
        "outside_gold_labels_share": float(outside.mean()),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=config.LABELS).tolist(),
    }


def by_group(y_true, y_pred, groups, exclusions=None) -> dict:
    y_true, y_pred, groups = np.asarray(y_true), np.asarray(y_pred), np.asarray(groups)
    exclusions = exclusions or {}
    return {g: _group_metrics(y_true[groups == g], y_pred[groups == g], exclusions.get(g, ()))
            for g in sorted(set(groups))}


def evaluate(y_true, y_pred, sources) -> dict:
    """Global metrics over the 7 labels plus per-source metrics over each source's own gold labels."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    out = _group_metrics(y_true, y_pred)
    out.pop("outside_gold_labels_count")
    out.pop("outside_gold_labels_share")
    out["confusion_matrix_labels"] = config.LABELS
    out["pred_distribution"] = {l: int((y_pred == l).sum()) for l in config.LABELS}
    out["by_source"] = by_group(y_true, y_pred, sources, config.PER_SOURCE_EXCLUDED_LABELS)
    return out


def summary(metrics: dict) -> dict:
    """Compact view for model selection tables."""
    return {"macro_f1": metrics["macro_f1"], "accuracy": metrics["accuracy"],
            "by_source_macro_f1": {s: m["macro_f1"] for s, m in metrics["by_source"].items()}}
