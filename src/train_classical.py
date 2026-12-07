"""M3: classical models. Grid search and ablations on validation, then refit on train + validation."""
import time

import joblib
import pandas as pd
from joblib import Parallel, delayed
from scipy.sparse import hstack
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import ComplementNB
from sklearn.svm import LinearSVC

from . import config
from .features import FEATURE_SET_ORDER, FEATURE_SETS, Featurizer, apply_variants, token_vocab_size
from .metrics import evaluate, summary
from .results import record_timing, write_json
from .splits import load_corpus

GRID = [
    ("logreg", "C", [0.5, 1, 2, 4]),
    ("linearsvc", "C", [0.1, 0.5, 1]),
    ("complementnb", "alpha", [0.1, 0.3, 1.0]),
]
N_JOBS = 4


def make_model(name: str, params: dict):
    if name == "logreg":
        return LogisticRegression(max_iter=3000, class_weight="balanced", random_state=config.SEED, **params)
    if name == "linearsvc":
        return LinearSVC(class_weight="balanced", random_state=config.SEED, **params)
    if name == "complementnb":
        return ComplementNB(**params)  # no class_weight option
    raise ValueError(name)


def build(train: pd.DataFrame, others: list, cfg: dict):
    """Apply cfg's text variants, fit the featurizer on train, transform the other frames."""
    train = apply_variants(train, cfg.get("variants", []))
    feat = Featurizer(cfg["features"], emojis=cfg.get("emojis", False))
    X = feat.fit_transform(train)
    return feat, X, [feat.transform(apply_variants(o, cfg.get("variants", []))) for o in others]


def fit_predict(cfg: dict, train: pd.DataFrame, test: pd.DataFrame):
    _, X, (Xt,) = build(train, [test], cfg)
    clf = make_model(cfg["model"], cfg["params"]).fit(X, train["label"])
    return clf.predict(Xt)


def train_bundle(cfg: dict, train: pd.DataFrame) -> dict:
    feat, X, _ = build(train, [], cfg)
    clf = make_model(cfg["model"], cfg["params"]).fit(X, train["label"])
    return {"featurizer": feat, "clf": clf, "config": dict(cfg)}


def predict_bundle(bundle: dict, df: pd.DataFrame):
    X = bundle["featurizer"].transform(apply_variants(df, bundle["config"].get("variants", [])))
    return bundle["clf"].predict(X)


def _fit_one(name, params, fs, X, y, Xv, val):
    start = time.perf_counter()
    clf = make_model(name, params).fit(X, y)
    seconds = time.perf_counter() - start
    m = evaluate(val["label"], clf.predict(Xv), val["source"])
    return {"model": name, "params": params, "features": fs, **summary(m)}, seconds


def grid_search(train: pd.DataFrame, val: pd.DataFrame) -> tuple[list, dict, dict]:
    blocks, vocab = {}, {}
    for block in ("word", "char"):
        feat, X, (Xv,) = build(train, [val], {"features": block})
        blocks[block] = (X, Xv)
        vocab[block] = feat.vocab_sizes()[block]
    mats = {fs: (hstack([blocks[b][0] for b in FEATURE_SETS[fs]], format="csr"),
                 hstack([blocks[b][1] for b in FEATURE_SETS[fs]], format="csr")) for fs in FEATURE_SET_ORDER}
    jobs = [(name, {key: v}, fs) for fs in FEATURE_SET_ORDER for name, key, values in GRID for v in values]
    out = Parallel(n_jobs=N_JOBS)(delayed(_fit_one)(n, p, fs, *mats[fs][:1], train["label"], mats[fs][1], val)
                                  for n, p, fs in jobs)
    fits = [r for r, _ in out]
    times = {f"{r['model']}|{r['params']}|{r['features']}": s for r, s in out}
    return fits, times, {"word": vocab["word"], "char": vocab["char"], "word+char": vocab["word"] + vocab["char"]}


def select(fits: list) -> dict:
    best = max(f["macro_f1"] for f in fits)
    tied = [f for f in fits if f["macro_f1"] == best]
    return min(tied, key=lambda f: FEATURE_SET_ORDER.index(f["features"]))


def ablations(base_cfg: dict, base_score: float, train: pd.DataFrame, val: pd.DataFrame) -> dict:
    variants = {
        "stem": {**base_cfg, "variants": ["stem"]},
        "no_hashtags": {**base_cfg, "variants": ["no_hashtags"]},
        "+emojis": {**base_cfg, "emojis": True},
    }
    scored = Parallel(n_jobs=N_JOBS)(delayed(_score_cfg)(cfg, train, val) for cfg in variants.values())
    rows = {}
    for (name, cfg), m in zip(variants.items(), scored):
        delta = m["macro_f1"] - base_score
        rows[name] = {"config": cfg, **summary(m), "delta_macro_f1": delta,
                      "adopted": bool(delta >= config.MIN_ABLATION_GAIN)}
    return rows


def _score_cfg(cfg, train, val):
    return evaluate(val["label"], fit_predict(cfg, train, val), val["source"])


def stem_vocab(train: pd.DataFrame) -> dict:
    stemmed = apply_variants(train, ["stem"])
    word_before = build(train, [], {"features": "word"})[0].vocab_sizes()["word"]
    word_after = build(stemmed, [], {"features": "word"})[0].vocab_sizes()["word"]
    return {"unique_tokens_before": token_vocab_size(train["text_nostop"]),
            "unique_tokens_after": token_vocab_size(stemmed["text_nostop"]),
            "word_tfidf_vocab_before": word_before, "word_tfidf_vocab_after": word_after}


def hashtag_stats(train: pd.DataFrame) -> dict:
    has = train["text_raw"].str.split().map(lambda ts: any(t.startswith("#") for t in ts))
    return {"train_rows_with_hashtag_by_source": has.groupby(train["source"]).sum().astype(int).to_dict(),
            "train_rows_by_source": train["source"].value_counts().to_dict()}


def emoji_stats(train: pd.DataFrame) -> dict:
    has = train["emojis"].ne("")
    return {"train_rows_with_emoji_by_source": has.groupby(train["source"]).sum().astype(int).to_dict()}


def _best_lr(fits: list, features: str) -> dict:
    lr_fits = [f for f in fits if f["model"] == "logreg" and f["features"] == features]
    return max(lr_fits, key=lambda f: f["macro_f1"])  # C values are distinct, no ties expected


def run() -> dict:
    t0 = time.perf_counter()
    df = load_corpus()
    train, val = df[df["split"] == "train"], df[df["split"] == "validation"]
    trainval = df[df["split"] != "test"]

    majority = DummyClassifier(strategy="most_frequent").fit(train[["uid"]], train["label"])
    majority_val = summary(evaluate(val["label"], majority.predict(val[["uid"]]), val["source"]))

    fits, fit_times, vocab = grid_search(train, val)
    best = select(fits)
    base_cfg = {"model": best["model"], "params": best["params"], "features": best["features"],
                "variants": [], "emojis": False}
    write_json(config.RESULTS_DIR / "classical_val.json", {
        "metric": "validation macro-F1 over the 7 labels; per-source macro-F1 over each source's own labels",
        "n_train": len(train), "n_validation": len(val),
        "vocab_sizes": vocab,
        "majority_baseline": {"predicted_label": str(majority.classes_[majority.class_prior_.argmax()]), **majority_val},
        "fits": fits,
        "best": best,
        "tie_break": "simpler feature set first: " + " < ".join(FEATURE_SET_ORDER),
    })
    record_timing("classical_grid_fit_seconds", fit_times)

    abl = ablations(base_cfg, best["macro_f1"], train, val)
    adopted = [k for k, v in abl.items() if v["adopted"]]
    final_cfg = {**base_cfg,
                 "variants": [v for v in ("no_hashtags", "stem") if v in adopted],
                 "emojis": "+emojis" in adopted}
    combined = None
    if len(adopted) > 1:
        combined = summary(_score_cfg(final_cfg, train, val))

    # Shortcut diagnostics (M5): LogisticRegression on the selected features, C chosen on validation.
    shortcut_lr = _best_lr(fits, best["features"])
    shortcut_cfg = {**final_cfg, "model": "logreg", "params": shortcut_lr["params"]}
    # Interpretable model (M6, demo) needs a word block; fall back to word+char when the selection has none.
    lr_features = best["features"] if "word" in FEATURE_SETS[best["features"]] else "word+char"
    lr_best = _best_lr(fits, lr_features)
    lr_cfg = {**final_cfg, "model": "logreg", "params": lr_best["params"], "features": lr_features}
    write_json(config.RESULTS_DIR / "ablations_val.json", {
        "base": {"config": base_cfg, "macro_f1": best["macro_f1"]},
        "min_gain": config.MIN_ABLATION_GAIN,
        "ablations": abl,
        "adopted": adopted,
        "combined_adopted": combined,
        "final_config": final_cfg,
        "interpretable_lr_config": lr_cfg,
        "interpretable_lr_selection": {"validation_macro_f1": lr_best["macro_f1"], "params": lr_best["params"],
                                       "features": lr_features,
                                       "features_differ_from_selection": lr_features != best["features"]},
        "shortcut_lr_config": shortcut_cfg,
        "shortcut_lr_selection": {"validation_macro_f1": shortcut_lr["macro_f1"], "params": shortcut_lr["params"]},
        "stem_vocab": stem_vocab(train),
        "hashtags": hashtag_stats(train),
        "emojis": emoji_stats(train),
    })

    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    cfgs = {"classical": final_cfg, "classical_lr": lr_cfg}
    bundles = Parallel(n_jobs=2)(delayed(train_bundle)(c, trainval) for c in cfgs.values())
    for (name, cfg), bundle in zip(cfgs.items(), bundles):
        bundle["config"].update(trained_on="train+validation", n_train=len(trainval))
        joblib.dump(bundle, config.CLASSICAL_MODEL if name == "classical" else config.CLASSICAL_LR_MODEL)
    record_timing("train_classical_seconds", time.perf_counter() - t0)
    return {"best": best, "final_config": final_cfg, "lr_config": lr_cfg}


if __name__ == "__main__":
    import json

    print(json.dumps(run(), indent=2, default=str))
