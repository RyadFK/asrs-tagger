# Data, baselines and 3-epoch runs, finished runs are skipped
$ErrorActionPreference = "Stop"
$PSNativeCommandUseErrorActionPreference = $true

function Train($model, $seed, $text = "narrative", $length = 512) {
    $name = if ($length -eq 512) { $model } else { "$model ($length tokens)" }
    $folder = ($name -replace '[^A-Za-z0-9.-]+', '_') + "__${text}__seed$seed"
    if (Test-Path "runs/$folder/logits.npz") { Write-Output "skip $folder"; return }
    python -m asrs_tagger.train --model $model --seed $seed --text $text --max-length $length
    if ($LASTEXITCODE -ne 0) { throw "failed: $folder" }
}

if (-not (Test-Path "data/processed/reports.parquet")) { python -m asrs_tagger.data }
python -m asrs_tagger.baselines tfidf
foreach ($seed in 0, 1, 2) { python -m asrs_tagger.baselines bow --seed $seed }

foreach ($seed in 0, 1, 2) { Train "distilroberta-base" $seed }
foreach ($seed in 0, 1, 2) { Train "microsoft/deberta-v3-base" $seed }

# with the synopsis, for comparison
Train "microsoft/deberta-v3-base" 0 "synopsis+narrative"

python -m asrs_tagger.evaluate
