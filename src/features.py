"""M2: feature builders (word / char TF-IDF, emoji block) and text variants."""
from functools import lru_cache

import numpy as np
import pandas as pd
from nltk.stem.isri import ISRIStemmer
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer

from . import arabic, config

FEATURE_SETS = {"word": ["word"], "char": ["char"], "word+char": ["word", "char"]}
# Used to break ties: a set earlier in this list is simpler.
FEATURE_SET_ORDER = ["word", "char", "word+char"]
TEXT_VARIANTS = ["no_hashtags", "stem"]

BLOCK_COLUMNS = {"word": "text_nostop", "char": "text_norm", "emoji": "emojis"}


def make_vectorizer(block: str) -> TfidfVectorizer:
    if block == "word":
        return TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    if block == "char":
        return TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3, sublinear_tf=True,
                               max_features=300000)
    if block == "emoji":
        return TfidfVectorizer(analyzer="char", ngram_range=(1, 1))
    raise ValueError(block)


class Featurizer:
    """Fits one TF-IDF block per feature family on the training rows and stacks them."""

    def __init__(self, feature_set: str, emojis: bool = False):
        self.feature_set = feature_set
        self.emojis = emojis
        self.blocks = FEATURE_SETS[feature_set] + (["emoji"] if emojis else [])
        self.vectorizers: dict[str, TfidfVectorizer] = {}

    def fit_transform(self, df: pd.DataFrame):
        mats = []
        for block in self.blocks:
            vec = make_vectorizer(block)
            mats.append(vec.fit_transform(df[BLOCK_COLUMNS[block]]))
            self.vectorizers[block] = vec
        return hstack(mats, format="csr")

    def transform(self, df: pd.DataFrame):
        return hstack([self.vectorizers[b].transform(df[BLOCK_COLUMNS[b]]) for b in self.blocks], format="csr")

    def vocab_sizes(self) -> dict:
        return {b: len(v.vocabulary_) for b, v in self.vectorizers.items()}

    def block_slice(self, block: str) -> slice:
        start = 0
        for b in self.blocks:
            size = len(self.vectorizers[b].vocabulary_)
            if b == block:
                return slice(start, start + size)
            start += size
        raise KeyError(block)

    def feature_names(self) -> np.ndarray:
        return np.concatenate([self.vectorizers[b].get_feature_names_out() for b in self.blocks])

    def feature_blocks(self) -> np.ndarray:
        return np.concatenate([[b] * len(self.vectorizers[b].vocabulary_) for b in self.blocks])


@lru_cache(maxsize=1)
def stopwords() -> frozenset:
    from .integrate import _stopwords  # same list and normalization as the phase 1 corpus

    return frozenset(_stopwords())


def clean_text(raw: str) -> tuple[str, str]:
    """text_raw -> (text_norm, text_nostop), exactly as integrate.py builds them."""
    norm = arabic.normalize(raw, config.NORMALIZE_TA_MARBUTA)
    return norm, arabic.remove_stopwords(norm, stopwords())


def add_text_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Build text_norm, text_nostop and emojis for a frame that only has text_raw (SemEval mixed, demo)."""
    df = df.copy()
    df["text_raw"] = df["text_raw"].fillna("")
    cleaned = df["text_raw"].map(clean_text)
    df["text_norm"] = cleaned.str[0]
    df["text_nostop"] = cleaned.str[1]
    df["emojis"] = df["text_raw"].map(arabic.extract_emojis)
    return df


def strip_hashtags(text: str) -> str:
    return " ".join(t for t in text.split() if not t.startswith("#"))


_stemmer = ISRIStemmer()


@lru_cache(maxsize=None)
def stem_word(word: str) -> str:
    return _stemmer.stem(word)


def stem_text(text: str) -> str:
    return " ".join(stem_word(t) for t in text.split())


def apply_variants(df: pd.DataFrame, variants) -> pd.DataFrame:
    """Rebuild text columns for the given text variants; identical for every split."""
    unknown = set(variants) - set(TEXT_VARIANTS)
    assert not unknown, unknown
    df = df.copy()
    if "no_hashtags" in variants:
        cleaned = df["text_raw"].map(strip_hashtags).map(clean_text)
        df["text_norm"] = cleaned.str[0]
        df["text_nostop"] = cleaned.str[1]
    if "stem" in variants:
        df["text_nostop"] = df["text_nostop"].map(stem_text)
    return df


def token_vocab_size(texts: pd.Series) -> int:
    return len({t for text in texts for t in text.split()})
