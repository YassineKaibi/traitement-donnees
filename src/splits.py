"""M1: stratified train/validation/test split of the corpus."""
import hashlib

import pandas as pd
from sklearn.model_selection import train_test_split

from . import config
from .results import read_csv, write_csv, write_json


def make_splits(df: pd.DataFrame) -> pd.Series:
    strata = df["label"] + "|" + df["source"]
    train, rest = train_test_split(df.index, train_size=config.TRAIN_SHARE, stratify=strata,
                                   random_state=config.SEED)
    val, test = train_test_split(rest, test_size=0.5, stratify=strata.loc[rest], random_state=config.SEED)
    split = pd.Series("train", index=df.index)
    split.loc[val] = "validation"
    split.loc[test] = "test"
    return split


def uid_hash(uids) -> str:
    """Fingerprint of a set of uids, to check that another machine built the same split."""
    return hashlib.sha256("\n".join(sorted(uids)).encode("utf-8")).hexdigest()


def load_corpus(with_splits: bool = True) -> pd.DataFrame:
    df = pd.read_csv(config.CORPUS_FILE)
    for col in ("text_norm", "text_nostop", "emojis", "text_raw"):
        df[col] = df[col].fillna("")
    if with_splits:
        splits = read_csv(config.SPLITS_FILE)
        df = df.merge(splits, on="uid", how="left", validate="one_to_one")
        assert df["split"].notna().all(), "corpus rows missing from splits.csv: re-run python -m src.splits"
    return df


def run() -> dict:
    df = load_corpus(with_splits=False)
    df["split"] = make_splits(df)

    assert df["uid"].is_unique
    sizes = df["split"].value_counts()
    assert [int(sizes[s]) for s in config.SPLITS] == [10965, 2350, 2350], sizes.to_dict()
    cells = df.groupby(["label", "source"])["split"].agg(lambda s: set(s))
    counts = df.groupby(["label", "source"]).size()
    for cell, seen in cells.items():
        if counts[cell] >= 3:
            assert seen == set(config.SPLITS), f"cell {cell} missing from a split"

    write_csv(df[["uid", "split"]], config.SPLITS_FILE)
    by_cell = {s: {l: {src: int(n) for src, n in g.groupby("source").size().items()}
                   for l, g in part.groupby("label")}
               for s, part in df.groupby("split")}
    report = {
        "seed": config.SEED,
        "stratify": "label|source",
        "rows": {s: int(sizes[s]) for s in config.SPLITS},
        "rows_total": len(df),
        "by_split_label_source": {s: by_cell[s] for s in config.SPLITS},
        "by_split_source": {s: df[df["split"] == s]["source"].value_counts().to_dict() for s in config.SPLITS},
        "test_uid_sha256": uid_hash(df.loc[df["split"] == "test", "uid"]),
        "side_sets": {
            "poems_reserve_rows": len(pd.read_csv(config.POEMS_RESERVE_FILE, usecols=["uid"])),
            "semeval_mixed_rows": len(pd.read_csv(config.SEMEVAL_MIXED_FILE, usecols=["source_id"])),
        },
    }
    write_json(config.RESULTS_DIR / "split.json", report)
    return report


if __name__ == "__main__":
    r = run()
    print(r["rows"], r["test_uid_sha256"][:12])
