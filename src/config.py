from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

CORPUS_FILE = PROCESSED_DIR / "corpus.csv"
POEMS_RESERVE_FILE = PROCESSED_DIR / "poems_reserve.csv"
SEMEVAL_MIXED_FILE = PROCESSED_DIR / "semeval_mixed.csv"
QUALITY_REPORT = REPORTS_DIR / "quality_report.json"
EDA_REPORT = REPORTS_DIR / "eda_stats.json"

SEED = 42

LABELS = ["joy", "sadness", "love", "anger", "fear", "surprise", "neutral"]
LABELS_FR = {
    "joy": "Joie", "sadness": "Tristesse", "love": "Amour", "anger": "Colère",
    "fear": "Peur", "surprise": "Surprise", "neutral": "Neutre",
}

# Source label -> target label. Labels absent from a mapping are dropped.
LABEL_MAP = {
    "poems": {"joy": "joy", "sad": "sadness", "love": "love"},
    "etda": {
        "none": "neutral", "anger": "anger", "joy": "joy", "sadness": "sadness",
        "love": "love", "fear": "fear", "surprise": "surprise",
        # "sympathy" dropped: solidarity/condolence toward others, not the writer's emotion.
    },
    "semeval": {
        "anger": "anger", "joy": "joy", "sadness": "sadness",
        "fear": "fear", "love": "love", "surprise": "surprise", "none": "neutral",
        # optimism, pessimism, anticipation, trust, disgust dropped.
    },
}

# Poems may make up at most this share of any label after capping.
MAX_POEM_SHARE = 0.5

# ة -> ه merges two letters; on because informal and classical text use both inconsistently.
NORMALIZE_TA_MARBUTA = True

SOURCES = {
    "poems": {
        "url": "https://raw.githubusercontent.com/sakibsh/Arabic-Poem-Emotion/main/Arabic%20Poems%20dataset.csv",
        "file": RAW_DIR / "poems.csv",
        "register": "classical_poetry",
        "variety": "classical_msa",
        "line_byte_cap": 32767,
    },
    "etda": {
        "url": "https://raw.githubusercontent.com/AmrMehasseb/Emotional-Tone/master/Emotional-Tone-Dataset.csv",
        "file": RAW_DIR / "etda.csv",
        "register": "tweet",
        "variety": "egyptian",
    },
    "semeval": {
        # Terms of use forbid redistribution: download only, never commit.
        "url": "http://saifmohammad.com/WebDocs/AIT-2018/AIT2018-DATA/SemEval2018-Task1-all-data.zip",
        "file": RAW_DIR / "semeval2018_task1.zip",
        "register": "tweet",
        "variety": "mixed_dialects",
        "members": [
            "SemEval2018-Task1-all-data/Arabic/E-c/2018-E-c-Ar-train.txt",
            "SemEval2018-Task1-all-data/Arabic/E-c/2018-E-c-Ar-dev.txt",
            "SemEval2018-Task1-all-data/Arabic/E-c/2018-E-c-Ar-test-gold.txt",
        ],
    },
}

# Phase 2/3: modeling and evaluation.
SPLITS_FILE = PROCESSED_DIR / "splits.csv"
RESULTS_DIR = REPORTS_DIR / "results"
MODELS_DIR = ROOT / "models"
NOTEBOOKS_DIR = ROOT / "notebooks"
CLASSICAL_MODEL = MODELS_DIR / "classical.joblib"
CLASSICAL_LR_MODEL = MODELS_DIR / "classical_lr.joblib"
PHASE23_REPORT = REPORTS_DIR / "phase23_report.md"

# Train share, then the remainder is split 50/50 into validation and test.
TRAIN_SHARE = 0.70
SPLITS = ["train", "validation", "test"]

# Labels shared by all three sources.
SHARED_LABELS = ["joy", "sadness", "love"]
# Too few test rows in these cells to measure an F1 (rule: per-source macro-F1).
PER_SOURCE_EXCLUDED_LABELS = {"semeval": ["neutral", "surprise"]}
# A text variant is adopted only if it raises validation macro-F1 by at least this much.
MIN_ABLATION_GAIN = 0.005

TRANSFORMER = {
    "model_name": "CAMeL-Lab/bert-base-arabic-camelbert-mix",
    "max_length": 256,
    "learning_rate": 2e-5,
    "batch_size": 16,
    "epochs": 3,
    "warmup_ratio": 0.1,
    "weight_decay": 0.01,
}
TRANSFORMER_PREDICTIONS = RESULTS_DIR / "test_predictions_camelbert.csv"
TRANSFORMER_REPORT = RESULTS_DIR / "transformer.json"

# Published results on the original datasets; tasks and splits differ from ours.
PUBLISHED_REFERENCES = {
    "poems": {"citation": "Shahriar et al. 2023", "model": "AraBERT", "task": "3 classes (joy, sadness, love)",
              "accuracy_pct": 76.5, "f1": 0.77},
    "etda": {"citation": "Al-Khatib & El-Beltagy 2017", "model": "Complement Naive Bayes",
             "task": "8 classes including sympathy", "accuracy_pct": 68.12},
    "semeval": {"citation": "Mohammad et al. 2018", "model": "best system, E-c Arabic",
                "task": "multi-label, 11 emotions", "jaccard_pct": 48.9, "macro_f1_pct": 46.1},
}
