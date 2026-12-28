# 10-epoch runs (a few hours on GPU), finished runs are skipped
$ErrorActionPreference = "Stop"

function Train($model, $seed, $epochs = 10, $length = 512) {
    $name = $model
    if ($length -ne 512) { $name += " ($length tokens)" }
    if ($epochs -ne 3) { $name += " ($epochs epochs)" }
    $folder = ($name -replace '[^A-Za-z0-9.-]+', '_') + "__narrative__seed$seed"
    if (Test-Path "runs/$folder/logits.npz") { Write-Output "skip $folder"; return }
    python -m asrs_tagger.train --model $model --seed $seed --epochs $epochs --max-length $length
    if ($LASTEXITCODE -ne 0) { throw "failed: $folder" }
}

foreach ($seed in 0, 1, 2) { Train "distilroberta-base" $seed }
foreach ($seed in 0, 1, 2) { Train "microsoft/deberta-v3-base" $seed }
python -m asrs_tagger.evaluate

# 1024 tokens instead of 512, slow
Train "microsoft/deberta-v3-base" 0 3 1024
python -m asrs_tagger.evaluate
