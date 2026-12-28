"""Fine-tuning of a Transformer for multi-label classification.

    python -m asrs_tagger.train --model distilroberta-base
    python -m asrs_tagger.train --model microsoft/deberta-v3-base
"""

import argparse
import time

import numpy as np
import torch
from torch import nn
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from .data import TEXT_MODES, load, load_labels
from .metrics import fit_thresholds, scores, sigmoid
from .runs import run_dir, save_logits


def encode(tokenizer, texts, max_length):
    """Token ids + share of truncated texts."""
    ids = tokenizer(texts, truncation=True, max_length=max_length)["input_ids"]
    return ids, float(np.mean([len(i) == max_length for i in ids]))


def batches(ids, size, rng=None):
    """Batches of similar lengths, to limit padding."""
    if rng is None:
        order = np.argsort([len(i) for i in ids], kind="stable")
        return [order[i : i + size] for i in range(0, len(order), size)]
    order = rng.permutation(len(ids))
    groups = [order[i : i + size * 50] for i in range(0, len(order), size * 50)]
    groups = [g[np.argsort([len(ids[i]) for i in g], kind="stable")] for g in groups]
    out = [g[i : i + size] for g in groups for i in range(0, len(g), size)]
    rng.shuffle(out)
    return out


def pad(tokenizer, ids, device):
    longest = max(len(i) for i in ids)
    tokens = torch.full((len(ids), longest), tokenizer.pad_token_id)
    mask = torch.zeros((len(ids), longest), dtype=torch.long)
    for row, seq in enumerate(ids):
        tokens[row, : len(seq)] = torch.tensor(seq)
        mask[row, : len(seq)] = 1
    return {"input_ids": tokens.to(device), "attention_mask": mask.to(device)}


def autocast(device):
    return torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda")


@torch.no_grad()
def predict(model, tokenizer, ids, device, size=64):
    model.eval()
    out = np.zeros((len(ids), model.config.num_labels), dtype="float32")
    for idx in batches(ids, size):
        with autocast(device):
            logits = model(**pad(tokenizer, [ids[i] for i in idx], device)).logits
        out[idx] = logits.float().cpu().numpy()
    return out


def fit(model, tokenizer, train_ids, y_train, val_ids, y_val, save_to, *, epochs, lr, batch, seed, device):
    """Train and save the best epoch (validation macro-F1)."""
    rng = np.random.default_rng(seed)
    y_train = torch.tensor(y_train)
    decay = [p for p in model.parameters() if p.ndim >= 2]
    no_decay = [p for p in model.parameters() if p.ndim < 2]  # biases and LayerNorm
    optimizer = torch.optim.AdamW(
        [{"params": decay, "weight_decay": 0.01}, {"params": no_decay, "weight_decay": 0.0}], lr=lr
    )
    total = epochs * int(np.ceil(len(train_ids) / batch))
    # 10% warmup
    schedule = get_linear_schedule_with_warmup(optimizer, int(0.1 * total), total)

    history, best = [], -1.0
    for epoch in range(1, epochs + 1):
        model.train()
        start, running = time.time(), 0.0
        for step, idx in enumerate(batches(train_ids, batch, rng), 1):
            with autocast(device):
                logits = model(**pad(tokenizer, [train_ids[i] for i in idx], device)).logits
            loss = nn.functional.binary_cross_entropy_with_logits(logits.float(), y_train[idx].to(device))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            schedule.step()
            optimizer.zero_grad()
            running += loss.item()
            if step % 200 == 0:
                print(f"  epoch {epoch} step {step}/{total // epochs} loss {running / step:.4f}", flush=True)
        p = sigmoid(predict(model, tokenizer, val_ids, device))
        f1 = scores(y_val, p, fit_thresholds(y_val, p))["macro_f1"]
        history.append({"epoch": epoch, "train_loss": running / step, "val_macro_f1": f1,
                        "seconds": round(time.time() - start)})
        print(history[-1], flush=True)
        if f1 > best:
            best = f1
            model.save_pretrained(save_to)
            tokenizer.save_pretrained(save_to)
    return history


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="microsoft/deberta-v3-base")
    p.add_argument("--data", default="data/processed")
    p.add_argument("--runs", default="runs")
    p.add_argument("--text", choices=TEXT_MODES, default="narrative")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--max-length", type=int, default=512)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--limit", type=int, help="use only N reports per split, for a quick check")
    a = p.parse_args()

    torch.manual_seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    labels = load_labels(a.data)
    tokenizer = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForSequenceClassification.from_pretrained(
        a.model,
        num_labels=len(labels),
        id2label=dict(enumerate(labels)),
        label2id={label: i for i, label in enumerate(labels)},
        problem_type="multi_label_classification",
        dtype=torch.float32,  # otherwise loaded in fp16 when the checkpoint is
    ).to(device)

    (x_train, y_train), (x_val, y_val), (x_test, y_test) = [
        load(a.data, s, a.text, a.limit) for s in ("train", "val", "test")
    ]
    train_ids, cut = encode(tokenizer, x_train, a.max_length)
    val_ids, _ = encode(tokenizer, x_val, a.max_length)
    test_ids, _ = encode(tokenizer, x_test, a.max_length)
    print(f"{device}: {len(train_ids)} training reports, {len(labels)} labels, {cut:.1%} truncated")

    # avoid overwriting the default run
    name = a.model
    if a.max_length != 512:
        name += f" ({a.max_length} tokens)"
    if a.epochs != 3:
        name += f" ({a.epochs} epochs)"
    weights = run_dir(a.runs, name, a.text, a.seed) / "model"
    history = fit(model, tokenizer, train_ids, y_train, val_ids, y_val, weights,
                  epochs=a.epochs, lr=a.lr, batch=a.batch, seed=a.seed, device=device)

    best = AutoModelForSequenceClassification.from_pretrained(weights, dtype=torch.float32).to(device)
    save_logits(
        a.runs, name, a.text, a.seed,
        (predict(best, tokenizer, val_ids, device), y_val),
        (predict(best, tokenizer, test_ids, device), y_test),
        {"n_train": len(train_ids), "truncated_share": cut, "history": history, "epochs": a.epochs,
         "lr": a.lr, "batch": a.batch, "max_length": a.max_length, "limit": a.limit,
         "device": torch.cuda.get_device_name() if device == "cuda" else "cpu"},
    )


if __name__ == "__main__":
    main()
