# asrs-tagger

Multi-label classification of NASA aviation safety reports with fine-tuned Transformers (PyTorch).

Pilots, controllers, cabin crews and mechanics send voluntary incident reports to the
[Aviation Safety Reporting System](https://asrs.arc.nasa.gov/) (ASRS). NASA analysts read them and add
"anomaly" tags: near mid-air collision, runway incursion, smoke in the cabin... The goal here is to
predict these tags from the text written by the reporter.

## Results

Test on 5,133 reports from 2021 and January 2022, 38 tags. Mean ± std over the seeds.

| Model | Seeds | macro-F1 | micro-F1 | macro ROC-AUC |
|---|---|---|---|---|
| fastText-like | 3 | 0.503 ± 0.002 | 0.610 ± 0.002 | 0.910 |
| DistilRoBERTa, 3 epochs | 3 | 0.546 ± 0.003 | 0.621 ± 0.018 | 0.912 |
| DeBERTa-v3, 3 epochs | 3 | 0.553 ± 0.002 | 0.649 ± 0.003 | 0.918 |
| DeBERTa-v3, 3 epochs, 1024 tokens | 1 | 0.554 | 0.640 | 0.921 |
| TF-IDF + logistic regression | 1 | 0.569 | 0.642 | 0.922 |
| DistilRoBERTa, 10 epochs | 3 | 0.578 ± 0.002 | 0.650 ± 0.003 | 0.922 |
| **DeBERTa-v3, 10 epochs** | 3 | **0.583 ± 0.002** | **0.658 ± 0.004** | **0.923** |

DeBERTa-v3 beats TF-IDF by 1.5 points of macro-F1 (95% bootstrap interval: 0.7 to 2.4). TF-IDF was much
harder to beat than I expected, and it trains in a few minutes on a CPU.

I started with 3 epochs, and both Transformers ended up below TF-IDF on the test set. Validation macro-F1
was still going up at that point, so I trained them for 10 epochs. I made that choice after seeing the
test scores, so the final gap may be a bit optimistic. The proper check would be on reports published
after January 2022.

A few things I noticed:

- The extra epochs mostly help on rare tags. On the 21 tags seen in less than 3% of the training reports,
  DeBERTa-v3 goes from 0.496 to 0.547 (TF-IDF: 0.530).
- 23% of the training reports are cut at 512 tokens, but going to 1024 changes nothing at 3 epochs, and
  training is 6 to 7 times slower.
- Per-tag thresholds matter a lot. With 0.5 everywhere, TF-IDF drops to 0.437 and DeBERTa-v3 to 0.537.

## Data

47,701 reports from 2012 to January 2022, from
[this copy of ASRS](https://huggingface.co/datasets/elihoole/asrs-aviation-reports). I kept the 38 tags
found in at least 1% of the training reports (2.4 tags per report on average).

| Split | Years | Reports |
|---|---|---|
| train | 2012 to 2019 | 37,596 |
| validation | 2020 | 4,972 |
| test | 2021 to January 2022 | 5,133 |

The split is by date because tags drift over time: FAR violations go from 6.5% of the reports in train to
18% in test. A random split would hide that.

Each report also has a synopsis, but it is written by the analysts after reading it. A new report has
none, so the models only see the narrative. With the synopsis, DeBERTa-v3 (3 epochs) goes from 0.553 to
0.593.

Thresholds, temperature and best epoch are all chosen on validation, for the baselines too.

## Usage

Python 3.12 or later. Install [PyTorch](https://pytorch.org/get-started/locally/) for your GPU first.

```bash
pip install -e .[dev,app]
python -m asrs_tagger.data
python -m asrs_tagger.baselines tfidf
python -m asrs_tagger.baselines bow
python -m asrs_tagger.train --model microsoft/deberta-v3-base --epochs 10
python -m asrs_tagger.evaluate
streamlit run app.py -- runs/microsoft_deberta-v3-base_10_epochs___narrative__seed0
```

`run_all.ps1` then `run_night.ps1` rerun everything in the table. Add `--limit 200` for a quick try.

## Limits

ASRS reports are voluntary and not verified by NASA, so tag counts say nothing about how often events
really happen. Tags are also human judgements, and I have no measure of how much analysts agree with each
other. This is a personal project, not a safety tool, and NASA has no part in it.
