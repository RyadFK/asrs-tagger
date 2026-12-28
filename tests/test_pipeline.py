"""Tests on made-up reports (no ASRS data here)."""

import csv
import sys

import numpy as np
import pytest

from asrs_tagger import baselines, data, evaluate, metrics, train

TOPICS = {
    "Conflict NMAC": "traffic passed very close and we took evasive action",
    "Inflight Event / Encounter Weather / Turbulence": "severe turbulence in cloud near the storm",
    "Ground Incursion Runway": "we crossed the hold short line onto the runway",
}


def write_export(path, years, per_year=30, seed=0):
    """Fake ASRS export."""
    rng = np.random.default_rng(seed)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["", "Time", "Events", "Report 1", "Report 1", "Report 2", "Report 1"])
        w.writerow(["ACN", "Date", "Anomaly", "Narrative", "Callback", "Narrative", "Synopsis"])
        for year in years:
            for k in range(per_year):
                tags = [t for t in TOPICS if rng.random() < 0.5] or ["Conflict NMAC"]
                text = ". ".join(TOPICS[t] for t in tags) + ", captain said."
                w.writerow([f"{year}{k:03d}", f"{year}{k % 12 + 1:02d}", "; ".join(tags), text,
                            "SECRET", "second pilot", "short summary"])


@pytest.fixture
def processed(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    raw.mkdir()
    write_export(raw / "a.csv", range(2018, 2022))
    write_export(raw / "b.csv", range(2021, 2025))  # 2021 is in both files
    out = tmp_path / "processed"
    monkeypatch.setattr(sys, "argv", ["data", "--raw", str(raw), "--out", str(out),
                                      "--train", "2018", "2020", "--val", "2021", "2021", "--test", "2022", "2024"])
    data.main()
    return out


def test_split_is_temporal_without_duplicates(processed):
    import pandas as pd

    df = pd.read_parquet(processed / "reports.parquet")
    assert df["acn"].is_unique
    assert df.groupby("split")["year"].agg(["min", "max"]).to_dict("index") == {
        "train": {"min": 2018, "max": 2020},
        "val": {"min": 2021, "max": 2021},
        "test": {"min": 2022, "max": 2024},
    }


def test_analyst_text_stays_out_of_the_input(processed):
    texts, y = data.load(processed, "test")
    assert "second pilot" in texts[0]
    assert not any("SECRET" in t or "short summary" in t for t in texts)
    assert y.shape == (90, 3)


def test_labels_come_from_training_years_only(tmp_path):
    write_export(tmp_path / "a.csv", [2020, 2021])
    with open(tmp_path / "a.csv", "a", encoding="utf-8") as f:
        f.write("999,202201,Brand New Tag,text,,,\n")
    df, labels, _ = data.build(data.read_exports(tmp_path), (2020, 2020), (2021, 2021), (2022, 2022))
    assert "Brand New Tag" not in labels
    assert sum(df[df["acn"] == "999"]["y"].iloc[0]) == 0


def test_ground_conflict_severity_is_not_a_label_of_its_own():
    cell = "Conflict Ground Conflict; Critical; Ground Incursion Runway; "
    assert data.split_labels(cell) == ["Conflict Ground Conflict, Critical", "Ground Incursion Runway"]


def test_thresholds_help_on_rare_labels():
    y = np.array([[1, 0], [1, 0], [0, 1], [0, 0], [0, 0]])
    p = np.array([[0.30, 0.1], [0.25, 0.1], [0.10, 0.4], [0.05, 0.1], [0.01, 0.1]])
    assert metrics.scores(y, p, np.array([0.5]))["macro_f1"] == 0
    assert metrics.scores(y, p, metrics.fit_thresholds(y, p))["macro_f1"] == 1


def test_temperature_recovers_overconfidence():
    rng = np.random.default_rng(0)
    z = rng.normal(size=(20000, 2))
    y = (rng.random(z.shape) < metrics.sigmoid(z)).astype(float)
    assert metrics.fit_temperature(3 * z, y) == pytest.approx(3, rel=0.05)


def tiny_transformer(folder):
    """Small random BERT, to run offline."""
    from transformers import BertConfig, BertForSequenceClassification, BertTokenizer

    words = sorted({w for t in TOPICS.values() for w in t.split()} | {"second", "pilot", "captain", "said"})
    folder.mkdir()
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", ".", ",", *words]
    (folder / "vocab.txt").write_text("\n".join(vocab), encoding="utf-8")
    BertTokenizer(str(folder / "vocab.txt")).save_pretrained(folder)
    config = BertConfig(vocab_size=len(vocab), hidden_size=32, num_hidden_layers=2,
                        num_attention_heads=2, intermediate_size=64, num_labels=3)
    BertForSequenceClassification(config).save_pretrained(folder)


def test_whole_chain(processed, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    tiny_transformer(tmp_path / "tiny")
    common = ["--data", str(processed)]
    for model in ("tfidf", "bow"):
        monkeypatch.setattr(sys, "argv", ["x", model, *common])
        baselines.main()
    monkeypatch.setattr(
        sys, "argv", ["x", "--model", "tiny", *common, "--epochs", "8", "--lr", "3e-3", "--max-length", "48"]
    )
    train.main()
    monkeypatch.setattr(sys, "argv", ["x", *common])
    evaluate.main()

    table = (tmp_path / "results" / "table.md").read_text(encoding="utf-8")
    assert all(name in table for name in ("tfidf", "bow", "tiny"))

    from asrs_tagger.predict import Tagger

    tagger = Tagger(tmp_path / "runs" / "tiny_48_tokens_8_epochs___narrative__seed0")
    text = "Severe turbulence in cloud near the storm. Captain said."
    assert tagger.tag(text)[0][0].startswith("Inflight Event")
    effects = tagger.explain(text, tagger.tag(text)[0][0])
    assert effects[0][1] > effects[1][1]
