# Arabic Emotion Detection

Seven-class emotion classification of Arabic text (joy, sadness, love, anger, fear, surprise, neutral) across three registers and varieties of Arabic: classical poetry, Egyptian tweets and multi-dialect tweets. The project follows CRISP-DM, from building a harmonized corpus out of three public datasets to modeling, evaluation, shortcut analysis and a demo application.

Academic project for the module *Traitement de Données* (subject 4), Institut Supérieur d'Informatique et de Mathématiques de Monastir, 2026/2027.
Authors: Mohamed Yassine Kaibi, Chanaz Jammoussi, Anes Selmi. Supervisor: Mme Mariem Gzara.

## Results

Held-out test set of 2,350 texts, never used for model selection. Per-source macro-F1 is computed over the labels present in that source (3 for poems, 7 for ETDA, 5 for SemEval).

| Model | Macro-F1 | Accuracy | Poems | ETDA | SemEval |
|---|---|---|---|---|---|
| Majority class (baseline) | 0.054 | 23.1% | 0.185 | 0.035 | 0.085 |
| Linear SVM, char n-grams (selected on validation) | 0.649 | 65.5% | 0.651 | 0.624 | 0.663 |
| Logistic regression, word + char n-grams (interpretable) | 0.663 | 66.2% | 0.631 | 0.654 | 0.679 |
| CAMeLBERT-Mix (fine-tuned) | **0.735** | **74.2%** | **0.755** | **0.725** | **0.747** |

Part of these scores comes from shortcuts rather than from emotion, and the project measures them:

- **Register.** A classifier separates poems from tweets with macro-F1 0.979, and four of the seven labels never occur in poems.
- **Transfer.** A model trained only on tweets scores 0.334 on poems over the three shared labels (chance level), against 0.572 when poems are in the training data.
- **Topic.** In ETDA, the neutral class is almost entirely tweets about the 2016 Rio Olympics. On emotional ETDA test tweets, the selected SVM predicts "neutral" for 169 of 189 Olympics tweets and for none of the 911 others; CAMeLBERT-Mix does so for 79 of 189.

Full analysis: [`reports/phase23_report.md`](reports/phase23_report.md) (generated, every number traced to a JSON file) and the French reports in [`reports/`](reports/).

## Data

| Source | Register | Variety | Texts in corpus | Origin |
|---|---|---|---|---|
| Arabic Poem Emotion | classical poetry | classical Arabic | 4,704 | [sakibsh/Arabic-Poem-Emotion](https://github.com/sakibsh/Arabic-Poem-Emotion) |
| ETDA (Emotional Tone) | tweets | Egyptian | 8,846 | [AmrMehasseb/Emotional-Tone](https://github.com/AmrMehasseb/Emotional-Tone) |
| SemEval-2018 Task 1 (E-c, Arabic) | tweets | mixed dialects | 2,115 | [Affect in Tweets](http://saifmohammad.com/WebPages/affectintweets.htm) |

The corpus has 15,665 texts after label harmonization, normalization, deduplication and a cap that keeps poems at most half of any label. Two side sets are kept apart and used only for extra tests: a reserve of 4,720 capped poems and 2,095 SemEval tweets carrying two or more emotions.

The datasets are downloaded at run time into `data/` (git-ignored). **The SemEval data must not be committed or redistributed**: its terms of use forbid it.

## Pipeline

| Phase | Module | What it does |
|---|---|---|
| 1. Data preparation | `src/integrate.py`, `src/sources/`, `src/arabic.py` | Download, parse, map labels to the 7 targets, normalize Arabic text, deduplicate, cap poems |
| 1. Exploration | `src/eda.py` | Figures 1 to 5, corpus statistics, Olympics topic leakage |
| 2. Split and features | `src/splits.py`, `src/features.py` | Stratified 70/15/15 split on label and source; TF-IDF word and char n-grams; stemming, hashtag and emoji variants |
| 3. Classical models | `src/train_classical.py` | 30-fit grid (logistic regression, linear SVM, complement Naive Bayes x 3 feature sets) and ablations, all on validation |
| 3. Transformer | `src/train_transformer.py` | CAMeLBERT-Mix fine-tuning (GPU), epoch chosen on validation |
| 3. Evaluation | `src/evaluate.py`, `src/metrics.py` | One metrics function for every model; per-source scores, confusion matrices, side sets |
| 3. Diagnostics | `src/shortcuts.py`, `src/explain.py`, `src/axis3.py` | Register and source classifiers, leave-one-source-out, Olympics tests; top features and explained predictions; results by register and variety |
| Deployment | `app.py` | Gradio demo |
| Reporting | `src/report.py`, `src/checks.py`, `src/run_all.py` | Report generation, encoding and reproducibility checks, orchestration |

## Getting started

Requires Python 3.11 or later (tested with 3.13 and 3.14).

```sh
git clone https://github.com/YassineKaibi/traitement-donnees.git
cd traitement-donnees
pip install -r requirements.txt

python -m src.integrate   # phase 1: download sources, build data/processed/corpus.csv
python -m src.eda         # phase 1 figures and statistics
python -m src.run_all     # phases 2 and 3 on CPU, about 8 minutes, then writes reports/phase23_report.md
```

Run modules as `python -m src.<module>` from the repository root: the package uses relative imports.

### Transformer

Fine-tuning needs a CUDA GPU; `run_all` skips it otherwise. On a machine without one, run [`notebooks/transformer_colab.ipynb`](notebooks/transformer_colab.ipynb) on Google Colab (GPU runtime). It clones this repository, rebuilds the corpus and split, stops if the test split differs from the local one, trains the model and downloads two files. Copy `test_predictions_camelbert.csv` and `transformer.json` into `reports/results/`, then run:

```sh
python -m src.evaluate    # adds the transformer to every table, figure and the generated report
```

With a local GPU, install `requirements-transformer.txt` and `run_all` trains it in the same pass.

### Demo

```sh
python app.py             # web UI: predicted emotion, probability of each class, top contributing words
python app.py --smoke     # predicts three example sentences without starting the UI
```

The demo uses the interpretable logistic regression: it gives a probability for each class, explains each prediction with word weights and runs without a GPU. Models are saved in `models/` (git-ignored) by `run_all`.

## Reproducibility

- Every random operation uses seed 42. `python -m src.checks repro` runs `run_all` twice and compares all result files byte for byte; the last check found them identical.
- Every number in `reports/phase23_report.md` is read from `reports/results/*.json` and listed with its JSON path in the report's appendix.
- The test set was used once per final model; all selection was done on validation.
- `python -m src.checks encoding` checks the file encoding conventions below.

## Repository layout

```
src/                  pipeline code (see the table above)
app.py                Gradio demo
notebooks/            Colab notebook for the transformer
reports/
  rapport_phase{1,2,3}.pdf   project reports (French)
  phase23_report.md          generated phase 2/3 report (English)
  results/                   JSON and CSV results
  figures/                   figures 1 to 10
requirements.txt              core dependencies
requirements-transformer.txt  torch, transformers, accelerate (GPU training only)
data/, models/                generated, git-ignored
```

## Conventions

- Code, comments and figure labels are in English; the reports are in French.
- `.py`, `.md`, `.csv` and `.txt` files are saved as UTF-8 with a BOM, and notebooks as pure-ASCII JSON, so that editors that default to Windows-1256 display Arabic correctly. Result `.json` files are plain UTF-8 without a BOM.

## References

- Shahriar, Al Roken and Zualkernan. *Classification of Arabic poetry emotions using deep learning.* Computers, 2023.
- Al-Khatib and El-Beltagy. *Emotional tone detection in Arabic tweets.* CICLing, 2017.
- Mohammad, Bravo-Marquez, Salameh and Kiritchenko. *SemEval-2018 Task 1: Affect in Tweets.* SemEval, 2018.
- Inoue, Alhafni, Baimukan, Bouamor and Habash. *The interplay of variant, size, and task type in Arabic pre-trained language models.* WANLP, 2021.

Each dataset remains under its own terms of use.
