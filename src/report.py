"""Write reports/phase23_report.md from the JSON results. Every number goes through Doc.num, which also
records it in the Appendix A manifest, so no number in the report is typed by hand."""
import platform
from importlib import metadata

from . import config
from .results import TIMINGS_FILE, read_json

R = config.RESULTS_DIR
FORMATS = {
    "f3": lambda v: f"{v:.3f}",
    "f4": lambda v: f"{v:.4f}",
    "pct": lambda v: f"{100 * v:.1f}%",
    "int": lambda v: str(int(v)),
    "raw": lambda v: str(v),
    "min": lambda v: f"{v / 60:.1f} min",
    "sec": lambda v: f"{v:.0f} s",
}
MODEL_NAMES = {"majority": "Majority class", "classical": "Final classical (selected)",
               "classical_lr": "Interpretable LR", "camelbert": "CAMeLBERT-Mix"}
SOURCE_NAMES = {"poems": "Poems (classical)", "etda": "ETDA (Egyptian tweets)", "semeval": "SemEval (tweets)"}

# Judgment, not computed: tagging of the top word features of the interpretable LR (section 8).
FEATURE_TAGS = {
    "joy": ("mostly emotion words",
            "مبروك (congratulations), بهجه, الفرحه, سعيده, فرحه, مبسوط, ضحك, السعاده; Egyptian dialect markers "
            "(اوي, حاجه, مبسوط); one Olympics bigram (الاوليمبياد حاجه)"),
    "sadness": ("mostly emotion words",
                "الموت, الحزن, خيبه, الوجع, الم, دمعه, حزين, حسره, الكابه, الفراق, للاسف, زعلان; "
                "one Olympics bigram (الاوليمبياد والله)"),
    "love": ("mostly emotion words, in the vocabulary of love poetry",
             "الحب, حب, الهوي, عشق, غرام, القلب, قلبك; poetic register markers (غزل is the name of the love-poetry "
             "genre, ليلي is the conventional beloved of that genre, قمر, الحسن)"),
    "anger": ("mostly named entities/topics and insults",
              "names and topics: زويل, ايران, صدام, داعش, مريم, التايملاين; insults: كسم, امك, عرص, الكلب; "
              "Gulf dialect markers that point to SemEval: مو, وش; emotion words are a minority (ينتقم, غضبي, ازعاج)"),
    "fear": ("mostly emotion words",
             "خايفه, خايف, خوف, مخيف, مرعب, خائفه, اخاف, مرعوبه, رعب, فوبيا, الخوف; prayer formulas يارب يستر; "
             "one Olympics bigram (الاوليمبياد ده)"),
    "surprise": ("mostly dialect markers and surprise expressions",
                 "Egyptian markers ازاي, دا, ياسيدي, ليه, احا, بجد; expressions فجاه, معقول, مفاجاه, مش معقول, "
                 "الصدمه, مش ممكن; one named entity (ترامب)"),
    "neutral": ("mostly named entities/topics (the Olympics) and function words, no emotion words",
                "الاوليمبياد and three bigrams containing it, بولت (Usain Bolt); function words قال, كانت, اهم, "
                "مش, المفروض, عشان"),
}


class Doc:
    def __init__(self):
        self.lines: list[str] = []
        self.manifest: list[tuple] = []
        self._cache: dict = {}

    def has(self, file: str) -> bool:
        return (R / file).exists()

    def get(self, file: str, *path):
        if file not in self._cache:
            self._cache[file] = read_json(R / file)
        v = self._cache[file]
        for k in path:
            v = v[k]
        return v

    def num(self, file: str, *path, fmt: str = "f3") -> str:
        written = FORMATS[fmt](self.get(file, *path))
        for k in path:
            assert "/" not in str(k) and "~" not in str(k), k
        entry = (written, file, "/" + "/".join(str(k) for k in path))
        if entry not in self.manifest:
            self.manifest.append(entry)
        return written

    def add(self, *lines: str) -> None:
        self.lines.extend(lines)


def _cell(text: str) -> str:
    return " ".join(str(text).split()).replace("|", "\\|")


def _models(d: Doc) -> list:
    return [m for m in ("majority", "classical", "classical_lr", "camelbert") if m in d.get("test_metrics.json", "models")]


def _best_on_test(d: Doc) -> str:
    models = d.get("test_metrics.json", "models")
    return max(models, key=lambda m: models[m]["macro_f1"])


def summary(d: Doc) -> None:
    t, s, sh = "test_metrics.json", "side_sets.json", "shortcuts.json"
    cam = "camelbert" in d.get(t, "models")
    d.add("## 1. Summary", "",
          f"On the held-out test set ({d.num('split.json', 'rows', 'test', fmt='int')} texts), the selected classical "
          f"model, a linear SVM on character n-grams chosen on validation, reaches macro-F1 "
          f"{d.num(t, 'models', 'classical', 'macro_f1')} and accuracy {d.num(t, 'models', 'classical', 'accuracy', fmt='pct')}, "
          f"against {d.num(t, 'models', 'majority', 'macro_f1')} for the majority-class baseline. "
          f"The interpretable logistic regression on word and character n-grams scores "
          f"{d.num(t, 'models', 'classical_lr', 'macro_f1')} on test; it ranked lower on validation, so it was not selected, "
          "and the selection was not revisited after seeing test results. "
          + (f"The fine-tuned CAMeLBERT-Mix transformer (trained on Colab, epoch kept on validation) "
             f"{'is the best model on test, with' if _best_on_test(d) == 'camelbert' else 'reaches'} macro-F1 "
             f"{d.num(t, 'models', 'camelbert', 'macro_f1')} and accuracy {d.num(t, 'models', 'camelbert', 'accuracy', fmt='pct')}, "
             f"and {d.num(t, 'models', 'camelbert', 'by_source', 'poems', 'macro_f1')} on poems, "
             f"{d.num(t, 'models', 'camelbert', 'by_source', 'etda', 'macro_f1')} on ETDA and "
             f"{d.num(t, 'models', 'camelbert', 'by_source', 'semeval', 'macro_f1')} on SemEval. " if cam else
             "The CAMeLBERT-Mix transformer could not be trained here (no GPU); its notebook is ready and its row reads "
             "\"pending Colab run\". ")
          + f"Per source, the selected classical model scores {d.num(t, 'models', 'classical', 'by_source', 'poems', 'macro_f1')} on poems, "
          f"{d.num(t, 'models', 'classical', 'by_source', 'etda', 'macro_f1')} on ETDA and "
          f"{d.num(t, 'models', 'classical', 'by_source', 'semeval', 'macro_f1')} on SemEval (each over that source's own labels). "
          f"Shortcut tests show that part of this performance comes from the register and the topic rather than the emotion: "
          f"a classifier separates poems from tweets with macro-F1 {d.num(sh, 'register_classifier', 'macro_f1')}, "
          f"a model trained only on tweets scores {d.num(sh, 'leave_one_source_out', 'by_source', 'poems', 'loso_macro_f1')} "
          f"on poems over the three shared labels (versus {d.num(sh, 'leave_one_source_out', 'by_source', 'poems', 'in_domain_macro_f1')} "
          "when poems are in the training data), and on ETDA the selected classical model predicts \"neutral\" for "
          f"{d.num(sh, 'olympics_neutral_rate', 'olympics', 'predicted_neutral', fmt='int')} of "
          f"{d.num(sh, 'olympics_neutral_rate', 'olympics', 'rows', fmt='int')} emotional tweets about the Olympics but for "
          f"{d.num(sh, 'olympics_neutral_rate', 'non_olympics', 'predicted_neutral', fmt='int')} of "
          f"{d.num(sh, 'olympics_neutral_rate', 'non_olympics', 'rows', fmt='int')} other emotional tweets. "
          + (f"CAMeLBERT-Mix shows the same topic shortcut"
             + (" to a lesser degree" if cam and d.get(t, 'olympics_neutral_rate_by_model', 'camelbert', 'olympics', 'neutral_rate')
                < d.get(sh, 'olympics_neutral_rate', 'olympics', 'neutral_rate') else "")
             + f" (neutral for "
             f"{d.num(t, 'olympics_neutral_rate_by_model', 'camelbert', 'olympics', 'predicted_neutral', fmt='int')} of the "
             f"{d.num(t, 'olympics_neutral_rate_by_model', 'camelbert', 'olympics', 'rows', fmt='int')} Olympics tweets and "
             f"{d.num(t, 'olympics_neutral_rate_by_model', 'camelbert', 'non_olympics', 'predicted_neutral', fmt='int')} of the "
             f"{d.num(t, 'olympics_neutral_rate_by_model', 'camelbert', 'non_olympics', 'rows', fmt='int')} others). " if cam else "")
          + f"On the SemEval tweets with two or more emotions set aside in phase 1, the selected classical model's predicted label is one of the tweet's emotions in "
          f"{d.num(s, 'semeval_mixed', 'hit_rate', fmt='pct')} of cases, against "
          f"{d.num(s, 'semeval_mixed', 'random_weighted_hit_rate', fmt='pct')} for a frequency-weighted random guess.", "")


def data_split(d: Doc) -> None:
    f = "split.json"
    d.add("## 2. Data split", "",
          f"Two-stage `train_test_split` with seed {d.num(f, 'seed', fmt='int')}, stratified on `label|source`: "
          "70% train, then the remaining 30% split 50/50 into validation and test (`src/splits.py`). "
          "Every (label, source) cell appears in all three splits (asserted in code). Assignments are in "
          "`data/processed/splits.csv`.", "",
          "| split | rows | poems | etda | semeval |", "|---|---|---|---|---|")
    for s in config.SPLITS:
        d.add(f"| {s} | {d.num(f, 'rows', s, fmt='int')} | "
              + " | ".join(d.num(f, 'by_split_source', s, src, fmt='int') for src in config.SOURCES) + " |")
    d.add("", "Per split x label x source counts are in `split.json` (`by_split_label_source`).", "",
          "Side sets, never used for training or selection: the poem reserve "
          f"({d.num(f, 'side_sets', 'poems_reserve_rows', fmt='int')} poems removed by the phase 1 poem cap) and the "
          f"SemEval mixed set ({d.num(f, 'side_sets', 'semeval_mixed_rows', fmt='int')} tweets with two or more target emotions).", "")


def features(d: Doc) -> None:
    v, a = "classical_val.json", "ablations_val.json"
    d.add("## 3. Feature engineering", "",
          "Vectorizers are fit on the training rows only (`src/features.py`).", "",
          "| feature set | input column | settings | vocabulary (train) |", "|---|---|---|---|",
          f"| word | `text_nostop` | TF-IDF, 1-2 grams, min_df=2, sublinear tf | {d.num(v, 'vocab_sizes', 'word', fmt='int')} |",
          f"| char | `text_norm` | TF-IDF char_wb, 2-5 grams, min_df=3, sublinear tf, max 300000 | {d.num(v, 'vocab_sizes', 'char', fmt='int')} |",
          f"| word+char | both | horizontal stack | {d.num(v, 'vocab_sizes', 'word+char', fmt='int')} |", "",
          "Text variants, applied identically to every split:", "",
          f"- `stem`: NLTK ISRI stemmer on each token of `text_nostop` (word features only). Distinct training tokens go from "
          f"{d.num(a, 'stem_vocab', 'unique_tokens_before', fmt='int')} to {d.num(a, 'stem_vocab', 'unique_tokens_after', fmt='int')}; "
          f"the word TF-IDF vocabulary (with bigrams, min_df=2) from {d.num(a, 'stem_vocab', 'word_tfidf_vocab_before', fmt='int')} "
          f"to {d.num(a, 'stem_vocab', 'word_tfidf_vocab_after', fmt='int')}.",
          "- `no_hashtags`: every token starting with `#` is deleted from `text_raw`, then normalization and stopword removal "
          f"are re-run. Only SemEval has hashtags: {d.num(a, 'hashtags', 'train_rows_with_hashtag_by_source', 'semeval', fmt='int')} "
          f"of its {d.num(a, 'hashtags', 'train_rows_by_source', 'semeval', fmt='int')} training tweets "
          f"(ETDA {d.num(a, 'hashtags', 'train_rows_with_hashtag_by_source', 'etda', fmt='int')}, poems "
          f"{d.num(a, 'hashtags', 'train_rows_with_hashtag_by_source', 'poems', fmt='int')}).",
          "- `+emojis`: an extra TF-IDF block of single emoji characters from the `emojis` column. Training rows with an emoji: "
          f"ETDA {d.num(a, 'emojis', 'train_rows_with_emoji_by_source', 'etda', fmt='int')}, SemEval "
          f"{d.num(a, 'emojis', 'train_rows_with_emoji_by_source', 'semeval', fmt='int')}, poems "
          f"{d.num(a, 'emojis', 'train_rows_with_emoji_by_source', 'poems', fmt='int')}.", "",
          f"Ablations on validation, one change at a time on the selected configuration (section 4). A variant is adopted only if "
          f"it raises validation macro-F1 by at least {d.num(a, 'min_gain', fmt='raw')}.", "",
          "| variant | val macro-F1 | change vs base (4 decimals, compared with the threshold) | SemEval val macro-F1 | adopted |", "|---|---|---|---|---|",
          f"| none (base) | {d.num(a, 'base', 'macro_f1')} | | {d.num(v, 'best', 'by_source_macro_f1', 'semeval')} | |")
    for name in ("stem", "no_hashtags", "+emojis"):
        d.add(f"| {name} | {d.num(a, 'ablations', name, 'macro_f1')} | {d.num(a, 'ablations', name, 'delta_macro_f1', fmt='f4')} | "
              f"{d.num(a, 'ablations', name, 'by_source_macro_f1', 'semeval')} | "
              f"{'yes' if d.get(a, 'ablations', name, 'adopted') else 'no'} |")
    d.add("", "Decisions and reasons:", "",
          "- Stemming: no effect, by construction. The selected model uses character n-grams of `text_norm` only, and stemming "
          "changes `text_nostop`, which this model does not read. Not adopted.",
          "- Hashtags: some SemEval hashtags name the emotion (#حزن), and SemEval tweets were partly collected through "
          "emotion-bearing queries, so hashtags can leak the label. Removing them is a leakage fix rather than a tuning step. "
          f"Removing them changes validation macro-F1 by {d.num(a, 'ablations', 'no_hashtags', 'delta_macro_f1', fmt='f3')} "
          "(SemEval macro-F1 drops from "
          f"{d.num(v, 'best', 'by_source_macro_f1', 'semeval')} to {d.num(a, 'ablations', 'no_hashtags', 'by_source_macro_f1', 'semeval')}), "
          "which is consistent with hashtags carrying label information. Following the adoption rule as written, the variant was "
          "not adopted, so the final models keep hashtags and part of their SemEval score may come from this leakage.",
          "- Emojis: no poem has an emoji, so an emoji block mostly tells the model that a text is a tweet; it strengthens the "
          f"source shortcut measured in section 7. The gain ({d.num(a, 'ablations', '+emojis', 'delta_macro_f1', fmt='f4')}) was below the "
          "threshold. Not adopted.", "")


def selection(d: Doc) -> None:
    v, a = "classical_val.json", "ablations_val.json"
    fits = d.get(v, "fits")
    d.add("## 4. Models and selection", "",
          f"Grid on validation ({d.num(v, 'n_train', fmt='int')} training rows, {d.num(v, 'n_validation', fmt='int')} validation rows), "
          "`class_weight=\"balanced\"` for LogisticRegression and LinearSVC (ComplementNB has no such option): "
          "LogisticRegression(max_iter=3000) with C in {0.5, 1, 2, 4}; LinearSVC with C in {0.1, 0.5, 1}; ComplementNB with alpha in "
          "{0.1, 0.3, 1.0}; each crossed with the three feature sets, 30 fits in all (`src/train_classical.py`). Selection by validation "
          "macro-F1 over the seven labels, ties broken by the simpler feature set (word < char < word+char). Per-source columns use each "
          "source's own labels (section 5). Best parameter value per model x feature set (all 30 fits in Appendix B):", "",
          "| model | features | best param | val macro-F1 | val accuracy | poems | etda | semeval |", "|---|---|---|---|---|---|---|---|")
    for model in ("logreg", "linearsvc", "complementnb"):
        for fs in ("word", "char", "word+char"):
            idx = [i for i, f in enumerate(fits) if f["model"] == model and f["features"] == fs]
            i = max(idx, key=lambda j: fits[j]["macro_f1"])
            p = next(iter(fits[i]["params"]))
            d.add(f"| {model} | {fs} | {p}={d.num(v, 'fits', i, 'params', p, fmt='raw')} | {d.num(v, 'fits', i, 'macro_f1')} | "
                  f"{d.num(v, 'fits', i, 'accuracy', fmt='pct')} | "
                  + " | ".join(d.num(v, 'fits', i, 'by_source_macro_f1', s) for s in ("poems", "etda", "semeval")) + " |")
    d.add("", f"Majority-class baseline on validation (predicts `{d.get(v, 'majority_baseline', 'predicted_label')}`): macro-F1 "
              f"{d.num(v, 'majority_baseline', 'macro_f1')}.", "",
          f"**Selected configuration:** {d.get(v, 'best', 'model')} with C={d.num(v, 'best', 'params', 'C', fmt='raw')} on "
          f"{d.get(v, 'best', 'features')} features, validation macro-F1 {d.num(v, 'best', 'macro_f1')}. No text variant was "
          "adopted (section 3). The best word+char fit (row word+char of linearsvc above) is only slightly lower, so the choice "
          "of char over word+char is close to a tie. The final model is refit on train + validation and saved to `models/classical.joblib`.", "",
          f"**Interpretable model:** LogisticRegression with C={d.num(a, 'interpretable_lr_selection', 'params', 'C', fmt='raw')} on "
          f"{d.get(a, 'interpretable_lr_selection', 'features')} features (best LogisticRegression on that feature set, validation "
          f"macro-F1 {d.num(a, 'interpretable_lr_selection', 'validation_macro_f1')}), refit on train + validation, saved to "
          "`models/classical_lr.joblib`. The plan asked for LogisticRegression on the selected features, but the selected set (char) has "
          "no word block, and section 8 and the demo need word-level features, so word+char was used (see section 12).", "",
          f"**Shortcut diagnostics model (section 7):** LogisticRegression with C={d.num(a, 'shortcut_lr_selection', 'params', 'C', fmt='raw')} "
          f"on the selected char features (best LogisticRegression on char, validation macro-F1 "
          f"{d.num(a, 'shortcut_lr_selection', 'validation_macro_f1')}).", "")


def test_results(d: Doc) -> None:
    t = "test_metrics.json"
    models = _models(d)
    d.add("## 5. Test results", "",
          "Each final model predicted the test set once (`src/evaluate.py`); the shared function `evaluate()` computes every metric. "
          "Test-set use: " + "; ".join(d.get(t, "test_set_usage")) + ".", "",
          "| model | description | test macro-F1 | test accuracy |", "|---|---|---|---|")
    for m in models:
        d.add(f"| {MODEL_NAMES[m]} | {_cell(d.get(t, 'model_descriptions', m))} | {d.num(t, 'models', m, 'macro_f1')} | "
              f"{d.num(t, 'models', m, 'accuracy', fmt='pct')} |")
    if "camelbert" not in models:
        d.add(f"| {MODEL_NAMES['camelbert']} | {config.TRANSFORMER['model_name']} | pending Colab run | pending Colab run |")
    d.add("", "Per-class test F1 (support in the last column):", "",
          "| label | " + " | ".join(MODEL_NAMES[m] for m in models if m != "majority") + " | support |",
          "|---|" + "---|" * (len(models) - 1) + "---|")
    for l in config.LABELS:
        d.add(f"| {l} | " + " | ".join(d.num(t, 'models', m, 'per_class', l, 'f1') for m in models if m != "majority")
              + f" | {d.num(t, 'models', 'classical', 'per_class', l, 'support', fmt='int')} |")
    d.add("", "Precision and recall of the selected model:", "", "| label | precision | recall |", "|---|---|---|")
    for l in config.LABELS:
        d.add(f"| {l} | {d.num(t, 'models', 'classical', 'per_class', l, 'precision')} | "
              f"{d.num(t, 'models', 'classical', 'per_class', l, 'recall')} |")
    d.add("", "Per source. Macro-F1 is computed only over the labels present in the source's gold set: poems over joy, sadness and "
              "love; ETDA over all seven; SemEval without neutral and surprise, which have only "
              f"{d.num(t, 'models', 'classical', 'by_source', 'semeval', 'excluded_labels_support', 'neutral', fmt='int')} and "
              f"{d.num(t, 'models', 'classical', 'by_source', 'semeval', 'excluded_labels_support', 'surprise', fmt='int')} test tweets "
              "(too few to measure; their rows still count in accuracy). \"Outside\" is the share of predictions that fall outside the "
              "labels present in that source; only poems can have a non-zero value.", "",
          "| source | n | model | macro-F1 | accuracy | outside |", "|---|---|---|---|---|---|")
    for s in config.SOURCES:
        for m in models:
            d.add(f"| {s} | {d.num(t, 'models', m, 'by_source', s, 'n', fmt='int')} | {MODEL_NAMES[m]} | "
                  f"{d.num(t, 'models', m, 'by_source', s, 'macro_f1')} | {d.num(t, 'models', m, 'by_source', s, 'accuracy', fmt='pct')} | "
                  f"{d.num(t, 'models', m, 'by_source', s, 'outside_gold_labels_share', fmt='pct')} |")
    p = ("published_references",)
    d.add("", "Published results on the original datasets, for orientation only: the tasks, label sets and splits differ from ours, "
              "so these are not like-for-like comparisons.", "",
          "| source | ours (test) | published |", "|---|---|---|",
          f"| poems | {_ours(d, 'poems')} (three classes, capped corpus) | "
          f"{d.get(t, *p, 'poems', 'model')}: accuracy {d.num(t, *p, 'poems', 'accuracy_pct', fmt='raw')}%, F1 "
          f"{d.num(t, *p, 'poems', 'f1', fmt='raw')}, {d.num(t, *p, 'poems', 'task', fmt='raw')} ({d.get(t, *p, 'poems', 'citation')}) |",
          f"| etda | {_ours(d, 'etda')} (seven classes, no sympathy) | "
          f"{d.get(t, *p, 'etda', 'model')}: accuracy {d.num(t, *p, 'etda', 'accuracy_pct', fmt='raw')}%, "
          f"{d.num(t, *p, 'etda', 'task', fmt='raw')} ({d.get(t, *p, 'etda', 'citation')}) |",
          f"| semeval | {_ours(d, 'semeval')} (macro-F1 over five labels, single-label subset) | "
          f"{d.num(t, *p, 'semeval', 'task', fmt='raw')}: Jaccard {d.num(t, *p, 'semeval', 'jaccard_pct', fmt='raw')}, macro-F1 "
          f"{d.num(t, *p, 'semeval', 'macro_f1_pct', fmt='raw')} ({d.get(t, *p, 'semeval', 'citation')}); not comparable |", "",
          "Confusion matrices: `figures/fig06_confusion_global.png` (all test rows, one panel per final model) and "
          "`figures/fig07_confusion_by_source.png` (selected model, by source).", "",
          "![fig06](figures/fig06_confusion_global.png)", "", "![fig07](figures/fig07_confusion_by_source.png)", "",
          "Main confusions of the selected model (fig07): on ETDA, joy, sadness and surprise tweets are often predicted as anger or "
          "neutral; on poems, the three classes are confused with each other; surprise is the weakest class overall.", "")
    transformer(d)


def _ours(d: Doc, source: str) -> str:
    t = "test_metrics.json"
    parts = []
    for m in ("classical", "camelbert"):
        if m in d.get(t, "models"):
            parts.append(f"{MODEL_NAMES[m]}: macro-F1 {d.num(t, 'models', m, 'by_source', source, 'macro_f1')}, accuracy "
                         f"{d.num(t, 'models', m, 'by_source', source, 'accuracy', fmt='pct')}")
    return "; ".join(parts)


def transformer(d: Doc) -> None:
    d.add("### Transformer (CAMeLBERT-Mix)", "")
    if d.has("token_lengths.json"):
        tl = "token_lengths.json"
        d.add(f"Input `text_norm`, head truncation at {d.num(tl, 'max_length', fmt='int')} tokens. Measured with the model's tokenizer "
              f"(tokens including [CLS] and [SEP]): tweets have at most {d.num(tl, 'by_register', 'tweet', 'max', fmt='int')} tokens, "
              f"so none is truncated; {d.num(tl, 'by_register', 'classical_poetry', 'share_over_256', fmt='pct')} of poems exceed "
              f"{d.num(tl, 'max_length', fmt='int')} tokens and {d.num(tl, 'by_register', 'classical_poetry', 'share_over_512', fmt='pct')} "
              "exceed 512, so the model sees only the beginning of long poems.", "")
    if d.has("transformer.json") and "camelbert" in d.get("test_metrics.json", "models"):
        f = "transformer.json"
        d.add(f"Fine-tuned on the train split on {d.get(f, 'gpu_name')}; kept epoch {d.num(f, 'kept_epoch', fmt='int')} "
              f"(validation macro-F1 {d.num(f, 'kept_validation_macro_f1')}); training time {d.num(f, 'train_seconds', fmt='min')}. "
              f"Colab environment: Python {d.get(f, 'versions', 'python')}, torch {d.get(f, 'versions', 'torch')}, transformers "
              f"{d.get(f, 'versions', 'transformers')}, fp16 {'on' if d.get(f, 'fp16') else 'off'}. The run's test uid hash "
              + ("matches the local split (`" + d.get(f, 'test_uid_sha256')[:12] + "...` in both `transformer.json` and `split.json`), "
                 "so it was evaluated on exactly the same test rows."
                 if d.get(f, 'test_uid_sha256') == d.get('split.json', 'test_uid_sha256') else "DOES NOT match the local split.")
              + " Unlike the classical final models, which were refit on train + validation, the transformer was trained on the train "
              "split only (validation picks the epoch).", "",
              "| epoch | train loss | val macro-F1 | val accuracy |", "|---|---|---|---|")
        for i, _ in enumerate(d.get(f, "validation_curve")):
            d.add(f"| {d.num(f, 'validation_curve', i, 'epoch', fmt='int')} | {d.num(f, 'validation_curve', i, 'train_loss')} | "
                  f"{d.num(f, 'validation_curve', i, 'macro_f1')} | {d.num(f, 'validation_curve', i, 'accuracy', fmt='pct')} |")
        curve = d.get(f, "validation_curve")
        if d.get(f, "kept_epoch") == len(curve):
            d.add("", "The kept epoch is the last of the planned three and validation macro-F1 was still rising slightly, so more "
                      "epochs might help. This was not tried: the test results are now known, and changing the schedule after "
                      "seeing them would break the test-set rule.")
        d.add("")
    else:
        status = d.get("test_metrics.json", "camelbert").get("status", "pending Colab run")
        d.add(f"Status: **{status}**. No CUDA GPU on this machine, so the model was not trained (the plan forbids CPU training). "
              "`notebooks/transformer_colab.ipynb` runs it on Colab; dropping `test_predictions_camelbert.csv` and `transformer.json` "
              "into `reports/results/` and running `python -m src.evaluate` adds it to every table, figure and this report.", "")


def side_sets(d: Doc) -> None:
    s = "side_sets.json"
    d.add("## 6. Side sets (selected classical model)", "",
          f"**Poem reserve** ({d.num(s, 'poems_reserve', 'rows', fmt='int')} poems: sadness "
          f"{d.num(s, 'poems_reserve', 'gold_distribution', 'sadness', fmt='int')}, love {d.num(s, 'poems_reserve', 'gold_distribution', 'love', fmt='int')}, "
          f"joy {d.num(s, 'poems_reserve', 'gold_distribution', 'joy', fmt='int')}): macro-F1 over joy, sadness and love "
          f"{d.num(s, 'poems_reserve', 'macro_f1')}, accuracy {d.num(s, 'poems_reserve', 'accuracy', fmt='pct')}; "
          f"{d.num(s, 'poems_reserve', 'outside_gold_labels_share', fmt='pct')} of predictions fall outside the three poem labels "
          f"(anger {d.num(s, 'poems_reserve', 'pred_distribution', 'anger', fmt='int')}, fear "
          f"{d.num(s, 'poems_reserve', 'pred_distribution', 'fear', fmt='int')}, surprise "
          f"{d.num(s, 'poems_reserve', 'pred_distribution', 'surprise', fmt='int')}). The reserve's label mix differs from the corpus "
          "(few joy poems), so its macro-F1 is not directly comparable with the test poems.", "",
          f"**SemEval mixed** ({d.num(s, 'semeval_mixed', 'rows', fmt='int')} tweets with two or more target emotions): the predicted label "
          f"is one of the tweet's emotions for {d.num(s, 'semeval_mixed', 'hit_count', fmt='int')} tweets, a hit rate of "
          f"{d.num(s, 'semeval_mixed', 'hit_rate', fmt='pct')}. A random guess drawn from the train + validation label frequencies "
          f"would hit {d.num(s, 'semeval_mixed', 'random_weighted_hit_rate', fmt='pct')} in expectation (computed exactly from each "
          "tweet's emotion set). Predicted labels:", "",
          "| label | predicted | hit rate when predicted |", "|---|---|---|")
    for l in config.LABELS:
        hit = (d.num(s, 'semeval_mixed', 'hit_rate_by_pred', l, fmt='pct')
               if l in d.get(s, 'semeval_mixed', 'hit_rate_by_pred') else "")
        d.add(f"| {l} | {d.num(s, 'semeval_mixed', 'pred_distribution', l, fmt='int')} | {hit} |")
    d.add("", "Surprise predictions rarely match (surprise occurs in only "
              f"{d.num(s, 'semeval_mixed', 'gold_label_occurrences', 'surprise', fmt='int')} of these tweets), and neutral is never "
              "predicted, which is consistent with these tweets all carrying emotions.", "")


def shortcuts(d: Doc) -> None:
    sh = "shortcuts.json"
    rc, sc = d.get(sh, "source_classifier", "labels"), d.get(sh, "source_classifier", "confusion_matrix")
    d.add("## 7. Shortcut tests", "",
          "Selected char features with LogisticRegression (C from selection), trained on train and scored on validation unless stated "
          "(`src/shortcuts.py`). These are diagnostics, not model selection.", "",
          f"**Register classifier** (poetry vs tweet): macro-F1 {d.num(sh, 'register_classifier', 'macro_f1')}. "
          f"**Source classifier**: macro-F1 {d.num(sh, 'source_classifier', 'macro_f1')} (`figures/fig08_source_confusion.png`). "
          f"Poems are almost never confused with tweets ({d.num(sh, 'source_classifier', 'confusion_matrix', rc.index('poems'), rc.index('etda'), fmt='int')} "
          f"and {d.num(sh, 'source_classifier', 'confusion_matrix', rc.index('poems'), rc.index('semeval'), fmt='int')} validation poems predicted "
          f"as ETDA and SemEval); most errors are between the two tweet sources ("
          f"{d.num(sh, 'source_classifier', 'confusion_matrix', rc.index('etda'), rc.index('semeval'), fmt='int')} ETDA tweets predicted as "
          f"SemEval, {d.num(sh, 'source_classifier', 'confusion_matrix', rc.index('semeval'), rc.index('etda'), fmt='int')} the other way).", "",
          "![fig08](figures/fig08_source_confusion.png)", "",
          "**Leave-one-source-out** on the shared labels joy, sadness and love (macro-F1 over these three). LOSO: trained on the other two "
          "sources (all splits), tested on every row of the held-out source. In-domain: trained on the train split of all three sources, "
          "tested on the validation rows of that source.", "",
          "| held-out source | LOSO train rows | LOSO test rows | LOSO macro-F1 | in-domain val rows | in-domain macro-F1 | gap |",
          "|---|---|---|---|---|---|---|")
    for s in config.SOURCES:
        b = ("leave_one_source_out", "by_source", s)
        d.add(f"| {s} | {d.num(sh, *b, 'train_rows', fmt='int')} | {d.num(sh, *b, 'test_rows', fmt='int')} | "
              f"{d.num(sh, *b, 'loso_macro_f1')} | {d.num(sh, *b, 'in_domain_rows', fmt='int')} | {d.num(sh, *b, 'in_domain_macro_f1')} | "
              f"{d.num(sh, *b, 'gap')} |")
    o, ab = ("olympics_neutral_rate",), ("olympics_ablation",)
    d.add("", "**Olympics topic.** ETDA neutral tweets are almost all about the 2016 Rio Olympics (phase 1). Among ETDA test tweets whose "
              "gold label is not neutral, the selected model predicts neutral for "
              f"{d.num(sh, *o, 'olympics', 'predicted_neutral', fmt='int')} of {d.num(sh, *o, 'olympics', 'rows', fmt='int')} Olympics "
              f"tweets ({d.num(sh, *o, 'olympics', 'neutral_rate', fmt='pct')}) and for "
              f"{d.num(sh, *o, 'non_olympics', 'predicted_neutral', fmt='int')} of {d.num(sh, *o, 'non_olympics', 'rows', fmt='int')} other "
              f"tweets ({d.num(sh, *o, 'non_olympics', 'neutral_rate', fmt='pct')}). In practice the model's \"neutral\" means "
              "\"about the Olympics\".", "",
          *_olympics_by_model(d),
          f"**Olympics ablation.** The diagnostic model was retrained on train without the "
          f"{d.num(sh, *ab, 'olympics_train_rows_removed', fmt='int')} ETDA Olympics tweets ("
          + (f"neutral training rows fall from {d.num(sh, *ab, 'neutral_train_rows_normal', fmt='int')} to "
             f"{d.num(sh, *ab, 'neutral_train_rows_removed', fmt='int')}" if "neutral_train_rows_normal" in d.get(sh, 'olympics_ablation') else "")
          + "), and both it and the normal diagnostic model were scored on the "
          f"{d.num(sh, *ab, 'test_rows', fmt='int')} test rows that are not ETDA Olympics tweets. Only "
          f"{d.num(sh, *ab, 'neutral_test_rows_left', fmt='int')} neutral rows remain in that subset.", "",
          "| model | macro-F1 (non-Olympics test) | neutral recall |", "|---|---|---|",
          f"| trained with Olympics tweets | {d.num(sh, *ab, 'normal', 'macro_f1')} | {d.num(sh, *ab, 'normal', 'neutral_recall')} |",
          f"| trained without Olympics tweets | {d.num(sh, *ab, 'removed', 'macro_f1')} | {d.num(sh, *ab, 'removed', 'neutral_recall')} |", "",
          "Neither model finds any of the remaining neutral rows. Without the Olympics topic there is almost no neutral class left to "
          "learn or to test, so this corpus cannot measure how well a model detects neutral text in general.", "",
          "**Interpretation.** Three shortcuts are visible. (1) Register: poems and tweets are almost perfectly separable, and four of the "
          "seven labels never occur in poems, so recognising a poem already removes most wrong answers; the selected model puts only "
          f"{d.num('test_metrics.json', 'models', 'classical', 'by_source', 'poems', 'outside_gold_labels_share', fmt='pct')} of test poems "
          "outside the three poem labels. (2) Transfer across registers is weak: a model that has never seen poems scores "
          f"{d.num(sh, 'leave_one_source_out', 'by_source', 'poems', 'loso_macro_f1')} on them, "
          "close to the chance level for three classes, so the emotion knowledge learned on tweets barely carries over to classical poetry; the gap is smaller "
          "between the two tweet sources. (3) Topic: the neutral class is learned as the Olympics topic; its test F1 "
          f"({d.num('test_metrics.json', 'models', 'classical', 'per_class', 'neutral', 'f1')}) measures topic detection, not neutrality. "
          "These tests show that these shortcuts exist; they do not give an exact share of the overall score that each one explains.", "")


def _olympics_by_model(d: Doc) -> list:
    t = "test_metrics.json"
    if "olympics_neutral_rate_by_model" not in d.get(t):
        return []
    o = ("olympics_neutral_rate_by_model",)
    lines = ["The same rates for every model (computed from each model's test predictions in `src/evaluate.py`):", "",
             "| model | Olympics tweets predicted neutral | other tweets predicted neutral |", "|---|---|---|"]
    for m in d.get(t, *o):
        lines.append(f"| {MODEL_NAMES[m]} | {d.num(t, *o, m, 'olympics', 'predicted_neutral', fmt='int')} of "
                     f"{d.num(t, *o, m, 'olympics', 'rows', fmt='int')} ({d.num(t, *o, m, 'olympics', 'neutral_rate', fmt='pct')}) | "
                     f"{d.num(t, *o, m, 'non_olympics', 'predicted_neutral', fmt='int')} of "
                     f"{d.num(t, *o, m, 'non_olympics', 'rows', fmt='int')} ({d.num(t, *o, m, 'non_olympics', 'neutral_rate', fmt='pct')}) |")
    rates = d.get(t, *o)
    if all(r["non_olympics"]["predicted_neutral"] == 0 for r in rates.values()):
        note = "No model predicts neutral for an emotional ETDA tweet unless it is about the Olympics"
        if "camelbert" in rates and all(rates["camelbert"]["olympics"]["neutral_rate"] < r["olympics"]["neutral_rate"]
                                        for m, r in rates.items() if m != "camelbert"):
            note += "; the transformer does so less often than the classical models, but the topic still drives its neutral class"
        lines += ["", note + ".", ""]
    else:
        lines.append("")
    return lines


def explain(d: Doc) -> None:
    tf, ex = "top_features.json", "explained_examples.json"
    d.add("## 8. Explainability (interpretable LR)", "",
          f"Top {d.num(tf, 'top_n', fmt='int')} word features (word block only, no char n-grams) per class by coefficient, "
          "`figures/fig09_top_features.png`. The tagging is my judgment from reading the lists.", "",
          "![fig09](figures/fig09_top_features.png)", "",
          "| class | top word features (highest first) | tag | evidence |", "|---|---|---|---|")
    for l in config.LABELS:
        words = " ، ".join(i["feature"] for i in d.get(tf, "by_class", l))
        tag, evidence = FEATURE_TAGS[l]
        d.add(f"| {l} | {_cell(words)} | {tag} | {_cell(evidence)} |")
    d.add("", "Anger is the class that relies most on names and topics (political figures, countries, insults), and neutral relies on "
              "the Olympics topic; joy, sadness, love and fear rely mostly on emotion words; surprise relies on Egyptian dialect "
              "expressions, which ties it to ETDA.", "",
          "Explained test examples (one correct and one wrong per gold class, drawn with seed 42; text cut at 200 characters, @handles "
          "masked). Contributions are coefficient x TF-IDF value for the predicted class; [w] marks a word feature, [c] a character "
          "n-gram (spaces shown as _).", "",
          "| source | gold | predicted | text | five top features for the prediction |", "|---|---|---|---|---|")
    for i, e in enumerate(d.get(ex, "examples")):
        feats = ", ".join(
            f"{f['feature'].replace(' ', '_')} [{f['block'][0]}] {d.num(ex, 'examples', i, 'top_features_for_pred', j, 'contribution')}"
            for j, f in enumerate(e["top_features_for_pred"]))
        d.add(f"| {e['source']} | {e['gold']} | {e['pred']} | {_cell(e['text'])} | {_cell(feats)} |")
    d.add("", "The wrong predictions show the shortcuts at work: a sadness tweet about the Rabaa events is predicted as anger from the "
              "political words رابعه and مصر, a neutral news tweet is predicted as anger from السيسي and الجزيره, and a love poem is "
              "predicted as joy from words that are not emotion words.", "")


def axis3(d: Doc) -> None:
    f = "axis3.json"
    d.add("## 9. Axis 3: variation by register and dialect", "",
          "In this corpus each variety comes from exactly one source (classical_msa = poems, egyptian = ETDA, mixed_dialects = SemEval), "
          "so variety, source and register effects cannot be separated. **The shares below reflect how each dataset was built and sampled "
          "(the phase 1 poem cap, classes dropped or absent per dataset), not how often people express each emotion in each variety.**", "",
          "| variety | rows | " + " | ".join(config.LABELS) + " |", "|---|---|" + "---|" * len(config.LABELS))
    for v in d.get(f, "distribution_by_variety"):
        d.add(f"| {v} | {d.num(f, 'distribution_by_variety', v, 'rows', fmt='int')} | "
              + " | ".join(f"{d.num(f, 'distribution_by_variety', v, 'counts', l, fmt='int')} "
                           f"({d.num(f, 'distribution_by_variety', v, 'shares', l, fmt='pct')})" for l in config.LABELS) + " |")
    d.add("", "| register | rows | " + " | ".join(config.LABELS) + " |", "|---|---|" + "---|" * len(config.LABELS))
    for r in d.get(f, "distribution_by_register"):
        d.add(f"| {r} | {d.num(f, 'distribution_by_register', r, 'rows', fmt='int')} | "
              + " | ".join(f"{d.num(f, 'distribution_by_register', r, 'counts', l, fmt='int')} "
                           f"({d.num(f, 'distribution_by_register', r, 'shares', l, fmt='pct')})" for l in config.LABELS) + " |")
    models = [m for m in d.get(f, "test_performance") if m != "majority"]
    d.add("", "Test macro-F1 by variety (copied from the per-source results of section 5, same label rules) and by register:", "",
          "| model | " + " | ".join(d.get(f, "test_performance", "classical", "by_variety")) + " | "
          + " | ".join(d.get(f, "test_performance", "classical", "by_register")) + " |",
          "|---|" + "---|" * (len(d.get(f, "test_performance", "classical", "by_variety"))
                              + len(d.get(f, "test_performance", "classical", "by_register"))))
    for m in models:
        tp = ("test_performance", m)
        d.add(f"| {MODEL_NAMES[m]} | " + " | ".join(d.num(f, *tp, 'by_variety', v, 'macro_f1') for v in d.get(f, *tp, 'by_variety'))
              + " | " + " | ".join(d.num(f, *tp, 'by_register', r, 'macro_f1') for r in d.get(f, *tp, 'by_register')) + " |")
    d.add("", "Per-class test F1 on the three shared labels, by variety:", "",
          "| model | variety | joy | sadness | love |", "|---|---|---|---|---|")
    for m in models:
        for v in d.get(f, "test_performance", m, "shared_label_f1_by_variety"):
            d.add(f"| {MODEL_NAMES[m]} | {v} | " + " | ".join(
                d.num(f, 'test_performance', m, 'shared_label_f1_by_variety', v, l) for l in config.SHARED_LABELS) + " |")
    d.add("", "![fig10](figures/fig10_emotions_by_variety.png)", "",
          "The macro-F1 by variety are over different label sets (three labels for classical_msa, seven for egyptian, five for mixed_dialects), "
          "so they do not rank the varieties by difficulty. " + _egyptian_claim(d) + " For the selected classical model, part of the ETDA joy and sadness errors go to anger and to "
          "the Olympics \"neutral\" class (fig07).", "")


def _egyptian_claim(d: Doc) -> str:
    """Which models have Egyptian tweets lowest on joy and sadness and highest on love (checked, not assumed)."""
    perf = d.get("axis3.json", "test_performance")
    holds = []
    for m, p in perf.items():
        if m == "majority":
            continue
        f1 = p["shared_label_f1_by_variety"]
        low = all(f1["egyptian"][l] == min(v[l] for v in f1.values()) for l in ("joy", "sadness"))
        high = f1["egyptian"]["love"] == max(v["love"] for v in f1.values())
        if low and high:
            holds.append(MODEL_NAMES[m])
    n = len([m for m in perf if m != "majority"])
    if not holds:
        return ""
    who = "every model" if len(holds) == n else ", ".join(holds)
    return (f"On the shared labels, the Egyptian tweets have the lowest joy and sadness F1 and the highest love F1 for {who} "
            "(table above).")


def demo(d: Doc) -> None:
    f = "demo_smoke.json"
    d.add("## 10. Demo", "",
          "`python app.py` starts a Gradio app (text box, button; predicted emotion, probability of each of the seven classes as bars, five "
          "top contributing words). It uses `models/classical_lr.joblib` and the training normalization (`src.arabic.normalize` and the "
          "phase 1 stopword list through `src.features.clean_text`). The UI was started locally and served its page. "
          "`python app.py --smoke` calls `predict(text)` on three sentences and writes `results/demo_smoke.json`:", "",
          "| example | text | prediction | probability | top contributing words |", "|---|---|---|---|---|")
    for name, e in d.get(f, "examples").items():
        words = ", ".join(f"{w['feature']} {d.num(f, 'examples', name, 'top_words', j, 'contribution')}"
                          for j, w in enumerate(e["top_words"]))
        d.add(f"| {name} | {_cell(e['text'])} | {e['pred']} | {d.num(f, 'examples', name, 'probabilities', e['pred'])} | {_cell(words)} |")
    d.add("")


def limitations(d: Doc) -> None:
    d.add("## 11. Limitations", "",
          "- Variety, register and source coincide in this corpus, so no result separates a dialect effect from a dataset effect.",
          "- Four labels (anger, fear, surprise, neutral) never occur in poems; any model can exploit the register to rule them out.",
          "- ETDA neutral is a topic class (the Olympics); the corpus cannot evaluate neutral detection outside that topic.",
          "- SemEval hashtags were kept (the removal did not meet the adoption threshold), so SemEval scores may include label leakage.",
          "- SemEval neutral and surprise have too few test tweets to measure; the SemEval macro-F1 covers five labels only.",
          "- Top anger features are political names and insults; the model will associate these names with anger in new text.",
          "- Long poems are truncated for the transformer; the classical models read whole poems.",
          "- The transformer was trained once (one seed) on the train split only, for the planned three epochs; the classical final "
          "models also saw the validation rows. Shortcut tests that need retraining (register and source classifiers, "
          "leave-one-source-out, Olympics ablation) were run for the classical diagnostic model only; for the transformer only the "
          "Olympics neutral rate, which reuses its test predictions, is available.",
          "- One split with one seed; no confidence intervals. Small differences, such as between the selected SVM and the "
          "interpretable LR, are within what another split could reverse.",
          "- The interpretable LR scored higher on test than the selected model; the selection was kept as made on validation.", "")


def not_done(d: Doc) -> None:
    cam = "camelbert" in d.get("test_metrics.json", "models")
    d.add("## 12. Not done / deviations from the plan", "")
    if not cam:
        d.add("- **M7 transformer not trained.** `torch.cuda.is_available()` is False on this machine (no NVIDIA GPU), and the plan "
              "forbids CPU training. `notebooks/transformer_colab.ipynb` is ready (ASCII JSON, `nbformat.validate` passes); it needs the "
              "code on the `main` branch of the GitHub repository. To check the code path, `python -m src.train_transformer --smoke DIR` was run on "
              "CPU with 64 train, 32 validation and 32 test rows for one epoch, writing only to a scratch directory; those outputs are "
              "not results and are not used anywhere. The notebook pins pandas and scikit-learn to the local versions and stops if "
              "Colab's test split hash differs from the local one.")
    d.add("- **Fit times** are not in `classical_val.json` but in `results/timings.json`, so that the result files are byte-identical "
          "across runs (wall-clock times never are).",
          "- **Interpretable LR features:** word+char instead of the selected char set, because char-only has no word block for "
          "section 8 and the demo. C was chosen on validation among the LogisticRegression word+char fits.",
          "- **Olympics ablation baseline:** the \"normal\" model is the diagnostic configuration trained on the train split (same data "
          "minus nothing), not the final model refit on train + validation, so that the two models differ only by the Olympics tweets.",
          "- **Random baseline for SemEval mixed** uses the train + validation label frequencies, the data the final model was fit on.",
          "- **`evaluate()`** is defined in `src/metrics.py` and imported by `src/evaluate.py`, to avoid a circular import with "
          "`src/train_classical.py`, which uses it for validation scores.",
          "- **Order in `run_all`:** M7 runs before M4 so that a GPU run is evaluated in the same pass.",
          "- **Hashtag variant:** the plan's adoption rule was applied literally, so the leakage fix was not adopted (section 3).",
          "- **Extra modules:** `src/results.py` (I/O), `src/metrics.py`, `src/report.py` (writes this report from the JSON files), "
          "`src/checks.py` (encoding and reproducibility checks). Phase 1 behavior is unchanged; `src/config.py` only gained new "
          "constants and paths.",
          "- **@handles** in the explained examples are replaced by @user.",
          "- **Environment:** Python and library versions differ from the plan's (section 13); phase 1 outputs were re-generated and "
          "matched the committed JSON byte for byte.", "")


def reproduction(d: Doc) -> None:
    d.add("## 13. Reproduction", "", "```sh", "pip install -r requirements.txt", "python -m src.integrate",
          "python -m src.run_all          # M1-M9 and this report", "python -m src.checks repro     # runs run_all twice, compares results",
          "python -m src.checks encoding  # encoding rules (rule 1.8)", "python app.py                  # demo",
          "# after the Colab run: copy test_predictions_camelbert.csv and transformer.json to reports/results/, then",
          "python -m src.evaluate", "```", "")
    pkgs = ["pandas", "scikit-learn", "numpy", "nltk", "scipy", "joblib", "matplotlib", "gradio", "torch", "transformers"]
    versions = []
    for p in pkgs:
        try:
            versions.append(f"{p}=={metadata.version(p)}")
        except metadata.PackageNotFoundError:
            versions.append(f"{p}: not installed")
    d.add(f"Python {platform.python_version()} on {platform.system()}. Library versions:", "", "```", *versions, "```",
          "torch and transformers were installed (CPU build) only for the smoke test and the tokenizer statistics.", "")
    if d.has("transformer.json"):
        v = d.get("transformer.json", "versions")
        d.add(f"The transformer ran on Colab ({d.get('transformer.json', 'gpu_name')}): Python {v['python']}, torch {v['torch']}, "
              f"transformers {v['transformers']}, with pandas and scikit-learn pinned by the notebook to the local versions.", "")
    if TIMINGS_FILE.exists() and "run_all" in read_json(TIMINGS_FILE):
        t = read_json(TIMINGS_FILE)["run_all"]
        steps = ", ".join(f"{k} {v:.0f} s" for k, v in t["steps_seconds"].items())
        d.add(f"Last `run_all` runtime (CPU, no transformer): {t['total_seconds'] / 60:.1f} min ({steps}); from `results/timings.json`.", "")
    if d.has("determinism.json"):
        r = d.get("determinism.json")
        runs = " and ".join(f"{s / 60:.1f} min" for s in r["run_all_total_seconds"])
        d.add(f"Reproducibility: `run_all` was run twice ({runs}); the {len(r['files_compared'])} result files "
              f"(JSON and CSV in `results/`, excluding {', '.join(r['excluded'])}) were "
              + ("byte-identical." if r["identical"] else f"NOT identical: {', '.join(r['differing'])}.") + "")
    else:
        d.add("Reproducibility check not run yet (`python -m src.checks repro`).")
    if d.has("encoding_check.json"):
        e = d.get("encoding_check.json")
        d.add("", f"Encoding check (`python -m src.checks encoding`): {e['files_checked']} created or generated files checked "
                  "(.py/.md/.csv/.txt start with the UTF-8 BOM, .ipynb is pure ASCII and validates, result .json files have no BOM and "
                  "parse); " + ("all pass." if e["all_ok"] else "failures: " + ", ".join(f["file"] for f in e["failures"]) + "."))
    d.add("")


def appendix(d: Doc) -> None:
    v = "classical_val.json"
    body = Doc()
    body._cache = d._cache
    body.add("## Appendix B. All 30 validation fits", "", "| # | model | params | features | val macro-F1 | val accuracy | poems | etda | semeval |",
             "|---|---|---|---|---|---|---|---|---|")
    for i, f in enumerate(d.get(v, "fits")):
        p = next(iter(f["params"]))
        body.add(f"| {i} | {f['model']} | {p}={body.num(v, 'fits', i, 'params', p, fmt='raw')} | {f['features']} | "
                 f"{body.num(v, 'fits', i, 'macro_f1')} | {body.num(v, 'fits', i, 'accuracy', fmt='pct')} | "
                 + " | ".join(body.num(v, 'fits', i, 'by_source_macro_f1', s) for s in ("poems", "etda", "semeval")) + " |")
    d.add("## Appendix A. Numbers manifest", "",
          "Every number in sections 1 to 10 (and Appendix B) as written, with the JSON file in `reports/results/` and its key path "
          "(JSON Pointer; list positions are 0-based). Percentages are the JSON fraction x 100 rounded to 1 decimal; F1, precision, "
          "recall and contributions are rounded to 3 decimals. Design constants of the plan and of `src/config.py` (70/15/15 split, "
          "hyperparameter grid, vectorizer settings, 200-character cut, 512 tokens, 30 fits, two or more emotions) are stated, not measured, and are not listed. Section 13 runtimes come from `timings.json`.", "",
          "| number as written | JSON file | key path |", "|---|---|---|")
    for written, file, path in d.manifest + [m for m in body.manifest if m not in d.manifest]:
        d.add(f"| {written} | {file} | `{path}` |")
    d.add("")
    d.lines.extend(body.lines)


def render() -> str:
    d = Doc()
    d.add("# Phases 2 and 3: modeling, evaluation and demo", "",
          "Arabic emotion detection, Traitement de Donnees, Sujet 4 (CRISP-DM). Generated by `python -m src.report` from the files in "
          "`reports/results/`; figures in `reports/figures/`.", "")
    for section in (summary, data_split, features, selection, test_results, side_sets, shortcuts, explain, axis3, demo,
                    limitations, not_done, reproduction, appendix):
        section(d)
    return "\n".join(d.lines)


def run() -> None:
    from . import checks

    # BOM: the user's editor otherwise decodes UTF-8 as cp1256.
    config.PHASE23_REPORT.write_text(render(), encoding="utf-8-sig")
    try:
        checks.encoding()
    except Exception as exc:  # outside a git checkout (e.g. Colab without history)
        print(f"encoding check skipped: {exc!r}")
    config.PHASE23_REPORT.write_text(render(), encoding="utf-8-sig")


if __name__ == "__main__":
    run()
