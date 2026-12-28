"""Saving of the val/test logits of a run."""

import json
import re
from pathlib import Path

import numpy as np


def run_dir(root, model, text, seed):
    return Path(root) / f"{re.sub(r'[^A-Za-z0-9.-]+', '_', model)}__{text}__seed{seed}"


def save_logits(root, model, text, seed, val, test, extra):
    out = run_dir(root, model, text, seed)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "logits.npz", val=val[0], y_val=val[1], test=test[0], y_test=test[1])
    info = {"model": model, "text": text, "seed": seed, **extra}
    (out / "run.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"saved {out}")
    return out
