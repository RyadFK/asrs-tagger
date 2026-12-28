"""Evaluate all the runs and write results/.

    python -m asrs_tagger.evaluate

Temperature and thresholds are fitted on validation.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

from .data import load_labels
from .metrics import (
    bootstrap_macro_f1,
    calibration_error,
    fit_temperature,
    fit_thresholds,
    scores,
    sigmoid,
)


def evaluate_run(folder, labels):
    z = np.load(folder / "logits.npz")
    y_val, y_test = z["y_val"], z["y_test"]
    temperature = fit_temperature(z["val"], y_val)
    p_val, p_test = sigmoid(z["val"] / temperature), sigmoid(z["test"] / temperature)
    thresholds = fit_thresholds(y_val, p_val)
    half = np.full(len(labels), 0.5)
    predicted = p_test >= thresholds
    result = {
        **json.loads((folder / "run.json").read_text(encoding="utf-8")),
        "n_test": len(y_test),
        "temperature": temperature,
        "calibration_error_before": calibration_error(y_test, sigmoid(z["test"])),
        "calibration_error_after": calibration_error(y_test, p_test),
        "test": scores(y_test, p_test, thresholds),
        "test_macro_f1_interval": bootstrap_macro_f1(y_test, p_test, thresholds),
        "test_with_0.5": scores(y_test, sigmoid(z["test"]), half),
        "per_label": {
            label: {
                "threshold": float(thresholds[j]),
                "f1": float(f1_score(y_test[:, j], predicted[:, j], zero_division=0)),
                "test_reports": int(y_test[:, j].sum()),
            }
            for j, label in enumerate(labels)
        },
    }
    (folder / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def table(results):
    """Markdown table, mean ± std over the seeds."""
    groups = {}
    for r in results:
        groups.setdefault((r["model"], r["text"]), []).append(r)

    def cell(runs, get):
        values = [get(r) for r in runs]
        spread = f" ± {np.std(values, ddof=1):.3f}" if len(values) > 1 else ""
        return f"{np.mean(values):.3f}{spread}"

    lines = [
        "| Model | Input | Seeds | macro-F1 | macro-F1 (0.5 cut-off) | micro-F1 | macro ROC-AUC | ECE |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for (model, text), runs in sorted(groups.items(), key=lambda g: np.mean([r["test"]["macro_f1"] for r in g[1]])):
        lines.append(
            f"| {model} | {text} | {len(runs)} | {cell(runs, lambda r: r['test']['macro_f1'])} "
            f"| {cell(runs, lambda r: r['test_with_0.5']['macro_f1'])} "
            f"| {cell(runs, lambda r: r['test']['micro_f1'])} "
            f"| {cell(runs, lambda r: r['test']['macro_auc'])} "
            f"| {cell(runs, lambda r: r['calibration_error_after'])} |"
        )
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", default="data/processed")
    p.add_argument("--runs", default="runs")
    p.add_argument("--out", default="results")
    a = p.parse_args()
    labels = load_labels(a.data)
    results = [evaluate_run(f.parent, labels) for f in sorted(Path(a.runs).glob("*/logits.npz"))]
    if any(r.get("limit") for r in results):
        print("WARNING: some runs used --limit; their scores are quick checks, not results.")
    out = Path(a.out)
    out.mkdir(exist_ok=True)
    (out / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    (out / "table.md").write_text(table(results) + "\n", encoding="utf-8")
    print(table(results))


if __name__ == "__main__":
    main()
