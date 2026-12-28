"""Build the train / validation / test tables from ASRS reports.

    python -m asrs_tagger.data

By default the reports come from a public copy of ASRS on Hugging Face (2012 to January 2022).
With --raw, they come from CSV files exported by hand from ASRS Database Online.

The labels are the values of the "Events / Anomaly" field, assigned by NASA analysts.
"""

import argparse
import json
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download

HUB_DATASET = "elihoole/asrs-aviation-reports"
HUB_REVISION = "f1e681e92cddae20d01fc498d685f1cf6a052d34"  # pinned

TEXT_MODES = ("narrative", "synopsis", "synopsis+narrative")


def read_export(path):
    """Read a CSV exported from ASRS Database Online (two header rows)."""
    raw = pd.read_csv(path, header=None, dtype=str, keep_default_na=False, encoding_errors="replace")
    header_row = next((i for i in range(min(5, len(raw))) if "ACN" in set(raw.iloc[i].str.strip())), None)
    if header_row is None:
        raise ValueError(f"{path}: no header row containing 'ACN'")
    fields = [f.strip() for f in raw.iloc[header_row]]
    body = raw.iloc[header_row + 1 :]

    def column(name, occurrence=0):
        """n-th column called `name` (names repeat: two aircraft, two reports...)."""
        positions = [i for i, f in enumerate(fields) if f == name]
        if occurrence < len(positions):
            return body[positions[occurrence]].str.strip()
        if occurrence == 0:
            raise ValueError(f"{path}: column '{name}' is missing")
        return pd.Series("", index=body.index)

    narratives = column("Narrative") + "\n" + column("Narrative", 1)
    return pd.DataFrame(
        {
            "acn": column("ACN"),
            "date": column("Date"),  # YYYYMM, no day in ASRS
            "narrative": narratives.str.strip(),
            "synopsis": column("Synopsis"),
            "anomaly": column("Anomaly"),
        }
    )


def read_hub():
    """Load the Hugging Face copy. Its splits are random, so they are merged and redone by date."""
    frames = []
    for part in ("train", "validation", "test"):
        path = hf_hub_download(
            HUB_DATASET, f"asrs-aviation-reports-{part}.jsonl", repo_type="dataset", revision=HUB_REVISION
        )
        frames.append(pd.read_json(path, lines=True, dtype=False))
    raw = pd.concat(frames, ignore_index=True).fillna("").astype(str)
    return pd.DataFrame(
        {
            "acn": raw["acn_num_ACN"].str.strip(),
            "date": raw["Time_Date"].str.strip(),
            "narrative": (raw["Report 1_Narrative"] + "\n" + raw["Report 2_Narrative"]).str.strip(),
            "synopsis": raw["Report 1.2_Synopsis"].str.strip(),
            "anomaly": raw["Events_Anomaly"],
        }
    )


def split_labels(cell):
    """'A; B; A' -> ['A', 'B']

    Commas are exported as semicolons: "Ground Conflict, Critical" comes out as
    "Ground Conflict; Critical" and has to be put back together.
    """
    labels = []
    for part in (p.strip() for p in cell.split(";")):
        if part in ("Critical", "Less Severe") and labels:
            labels[-1] += f", {part}"
        elif part:
            labels.append(part)
    return sorted(set(labels))


def assign_split(year, train, val, test):
    for name, (first, last) in {"train": train, "val": val, "test": test}.items():
        if first <= year <= last:
            return name
    return None


def read_exports(raw_dir):
    files = sorted(Path(raw_dir).glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"no .csv file in {raw_dir}")
    return pd.concat([read_export(f) for f in files], ignore_index=True)


def build(df, train, val, test, min_share=0.01):
    counts = {"rows_read": len(df)}

    df = df[df["acn"].str.fullmatch(r"\d+") & df["date"].str.fullmatch(r"\d{6}")]
    df = df.drop_duplicates("acn")
    df = df[(df["narrative"] != "") & (df["anomaly"] != "")]
    counts["usable_reports"] = len(df)

    df["year"] = df["date"].str[:4].astype(int)
    df["split"] = [assign_split(y, train, val, test) for y in df["year"]]
    df = df[df["split"].notna()].sort_values(["date", "acn"]).reset_index(drop=True)
    df["tags"] = df["anomaly"].map(split_labels)

    # labels picked on the training years only
    in_train = df[df["split"] == "train"]
    share = in_train["tags"].explode().value_counts() / max(len(in_train), 1)
    labels = sorted(share[share >= min_share].index)
    index = {label: i for i, label in enumerate(labels)}
    df["y"] = [[int(label in set(tags)) for label in index] for tags in df["tags"]]

    stats = {
        **counts,
        "reports_per_split": df["split"].value_counts().to_dict(),
        "reports_per_year": {str(k): int(v) for k, v in df["year"].value_counts().sort_index().items()},
        "n_labels": len(labels),
        "mean_labels_per_report": float(df["y"].map(sum).mean()),
        "label_share": {
            split: dict(zip(labels, pd.DataFrame(g["y"].tolist()).mean().round(4).tolist()))
            for split, g in df.groupby("split")
        },
    }
    return df[["acn", "date", "year", "split", "narrative", "synopsis", "y"]], labels, stats


def load(processed_dir, split, text_mode="narrative", limit=None):
    import numpy as np

    df = pd.read_parquet(Path(processed_dir) / "reports.parquet")
    df = df[df["split"] == split]
    if limit and limit < len(df):
        df = df.sample(limit, random_state=0)
    texts = {
        "narrative": df["narrative"],
        "synopsis": df["synopsis"],
        "synopsis+narrative": df["synopsis"] + "\n" + df["narrative"],
    }[text_mode]
    return texts.tolist(), np.array(df["y"].tolist(), dtype="float32")


def load_labels(processed_dir):
    return json.loads((Path(processed_dir) / "labels.json").read_text(encoding="utf-8"))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", help="folder of CSV exports; default: the Hugging Face copy")
    p.add_argument("--out", default="data/processed")
    p.add_argument("--train", nargs=2, type=int, default=(2012, 2019), metavar=("FIRST", "LAST"))
    p.add_argument("--val", nargs=2, type=int, default=(2020, 2020), metavar=("FIRST", "LAST"))
    p.add_argument("--test", nargs=2, type=int, default=(2021, 2022), metavar=("FIRST", "LAST"))
    p.add_argument("--min-share", type=float, default=0.01, help="drop labels rarer than this in train")
    a = p.parse_args()

    df, labels, stats = build(read_exports(a.raw) if a.raw else read_hub(), a.train, a.val, a.test, a.min_share)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out / "reports.parquet")
    (out / "labels.json").write_text(json.dumps(labels, indent=2), encoding="utf-8")
    (out / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in stats.items() if k != "label_share"}, indent=2))


if __name__ == "__main__":
    main()
