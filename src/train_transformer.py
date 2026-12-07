"""M7: fine-tune CAMeLBERT-Mix on the train split (GPU only), keep the best validation epoch, predict test once.

    python -m src.train_transformer                 # full run, needs CUDA
    python -m src.train_transformer --token-stats   # tokenizer length statistics only (CPU)
    python -m src.train_transformer --smoke DIR     # tiny CPU run to check the code path; writes only to DIR
"""
import argparse
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import config
from .metrics import evaluate, summary
from .results import write_csv, write_json
from .splits import load_corpus, uid_hash

P = config.TRANSFORMER
LABEL2ID = {l: i for i, l in enumerate(config.LABELS)}


def token_length_stats(tokenizer=None) -> dict:
    from transformers import AutoTokenizer

    tokenizer = tokenizer or AutoTokenizer.from_pretrained(P["model_name"])
    df = load_corpus(with_splits=False)
    lengths = pd.Series([len(ids) for ids in tokenizer(list(df["text_norm"]))["input_ids"]], index=df.index)
    out = {"model_name": P["model_name"], "counted": "tokens including [CLS] and [SEP], no truncation",
           "max_length": P["max_length"], "by_register": {}}
    for reg, s in lengths.groupby(df["register"]):
        out["by_register"][reg] = {"rows": len(s), "max": int(s.max()), "median": float(s.median()),
                                   "share_over_256": float((s > 256).mean()), "share_over_512": float((s > 512).mean())}
    return out


def _encode(tokenizer, frame: pd.DataFrame) -> list:
    enc = tokenizer(list(frame["text_norm"]), truncation=True, max_length=P["max_length"])
    return [{"input_ids": ids, "attention_mask": am, "labels": LABEL2ID[l]}
            for ids, am, l in zip(enc["input_ids"], enc["attention_mask"], frame["label"])]


def _predict(model, loader, device, use_fp16) -> np.ndarray:
    import torch

    model.eval()
    out = []
    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items() if k != "labels"}
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_fp16):
                out.append(model(**batch).logits.argmax(-1).cpu().numpy())
    return np.array(config.LABELS)[np.concatenate(out)]


def run(smoke_dir: Path | None = None) -> dict:
    import torch
    from torch.utils.data import DataLoader
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding,
                              get_linear_schedule_with_warmup, set_seed)

    if not torch.cuda.is_available() and smoke_dir is None:
        raise SystemExit("No CUDA GPU: not training on CPU. Use notebooks/transformer_colab.ipynb.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_fp16 = device.type == "cuda"
    set_seed(config.SEED)

    df = load_corpus()
    train, val, test = (df[df["split"] == s] for s in config.SPLITS)
    epochs = P["epochs"]
    if smoke_dir is not None:
        train, val, test = (x.sample(n, random_state=config.SEED) for x, n in ((train, 64), (val, 32), (test, 32)))
        epochs = 1

    tokenizer = AutoTokenizer.from_pretrained(P["model_name"])
    collate = DataCollatorWithPadding(tokenizer)
    gen = torch.Generator().manual_seed(config.SEED)
    train_loader = DataLoader(_encode(tokenizer, train), batch_size=P["batch_size"], shuffle=True, generator=gen,
                              collate_fn=collate)
    val_loader = DataLoader(_encode(tokenizer, val), batch_size=64, collate_fn=collate)
    test_loader = DataLoader(_encode(tokenizer, test), batch_size=64, collate_fn=collate)

    counts = train["label"].value_counts().reindex(config.LABELS).fillna(0).to_numpy()
    weights = len(train) / (len(config.LABELS) * np.maximum(counts, 1))
    loss_fn = torch.nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=device))

    model = AutoModelForSequenceClassification.from_pretrained(
        P["model_name"], num_labels=len(config.LABELS), id2label=dict(enumerate(config.LABELS)), label2id=LABEL2ID,
    ).to(device)
    no_decay = ("bias", "LayerNorm.weight")
    groups = [
        {"params": [p for n, p in model.named_parameters() if not any(k in n for k in no_decay)],
         "weight_decay": P["weight_decay"]},
        {"params": [p for n, p in model.named_parameters() if any(k in n for k in no_decay)], "weight_decay": 0.0},
    ]
    optimizer = torch.optim.AdamW(groups, lr=P["learning_rate"])
    total_steps = len(train_loader) * epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(P["warmup_ratio"] * total_steps), total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)

    curve, best_f1, best_state, best_epoch = [], -1.0, None, None
    start = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        losses = []
        for batch in train_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            labels = batch.pop("labels")
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_fp16):
                logits = model(**batch).logits
            loss = loss_fn(logits.float(), labels)
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            losses.append(loss.item())
        val_metrics = summary(evaluate(val["label"], _predict(model, val_loader, device, use_fp16), val["source"]))
        curve.append({"epoch": epoch, "train_loss": float(np.mean(losses)), **val_metrics})
        print(f"epoch {epoch}: loss {np.mean(losses):.4f}, val macro-F1 {val_metrics['macro_f1']:.4f}", flush=True)
        if val_metrics["macro_f1"] > best_f1:
            best_f1, best_epoch = val_metrics["macro_f1"], epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    train_seconds = time.perf_counter() - start

    model.load_state_dict(best_state)
    test_pred = _predict(model, test_loader, device, use_fp16)  # the only test-set prediction

    out_dir = smoke_dir or config.RESULTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(pd.DataFrame({"uid": test["uid"], "source": test["source"], "label": test["label"], "pred": test_pred}),
              out_dir / config.TRANSFORMER_PREDICTIONS.name)
    import transformers

    report = {
        "model_name": P["model_name"], "hyperparameters": P, "seed": config.SEED,
        "input": "text_norm, head truncation", "class_weights": dict(zip(config.LABELS, weights.tolist())),
        "validation_curve": curve, "kept_epoch": best_epoch, "kept_validation_macro_f1": best_f1,
        "train_seconds": train_seconds, "device": device.type,
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else None, "fp16": use_fp16,
        "test_uid_sha256": uid_hash(test["uid"]), "n_train": len(train), "n_validation": len(val), "n_test": len(test),
        "versions": {"python": platform.python_version(), "torch": torch.__version__,
                     "transformers": transformers.__version__},
        "token_lengths": token_length_stats(tokenizer), "smoke": smoke_dir is not None,
    }
    write_json(out_dir / config.TRANSFORMER_REPORT.name, report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--token-stats", action="store_true")
    parser.add_argument("--smoke", type=Path)
    args = parser.parse_args()
    if args.token_stats:
        write_json(config.RESULTS_DIR / "token_lengths.json", token_length_stats())
    else:
        r = run(args.smoke)
        print({k: r[k] for k in ("kept_epoch", "kept_validation_macro_f1", "train_seconds", "gpu_name")})
