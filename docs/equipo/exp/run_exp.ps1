# Experimentos EXP-01..03 en el cluster (4 nodos)
# Uso (raiz del repo, .venv activo):
#   powershell -ExecutionPolicy Bypass -File .\docs\equipo\exp\run_exp.ps1
$out = "docs/equipo/exp"
$log = "$out/exp_log.txt"
"EXP inicio $(Get-Date -Format o)" | Tee-Object $log

docker compose down -v 2>&1 | Out-Null
docker compose up -d 2>&1 | Out-Null
for ($i = 0; $i -lt 60; $i++) {
    Start-Sleep 2
    $s = python -m client.cli summary 2>$null | ConvertFrom-Json
    $up = @($s.nodes | Where-Object { $_.state -eq "UP" }).Count
    if ($up -ge 4) { break }
}
"nodos UP: $up" | Tee-Object -Append $log

$archivos = @("exp01_normalizar", "exp02_velocidad_lineal", "exp02_velocidad_mlp", "exp03_cnn_capas")
$jobs = @()
foreach ($a in $archivos) {
    $r = python -m client.cli submit --file "experiments/$a.json"
    $r | Out-File -Encoding utf8 "$out/${a}_submit.json"
    $j = $r | ConvertFrom-Json
    "$a -> $($j.request_id) total=$($j.total) already=$($j.already_existing)" | Tee-Object -Append $log
    $jobs += $j.job_ids
}

$t0 = Get-Date
do {
    Start-Sleep 3
    $s = python -m client.cli summary | ConvertFrom-Json
    $el = [math]::Round(((Get-Date) - $t0).TotalSeconds, 1)
    "[$el s] $($s.done) DONE, $($s.failed) FAILED, $($s.pending) pend, $($s.running) corriendo" | Tee-Object -Append $log
} while ($s.pending + $s.running -gt 0)

$res = @()
foreach ($id in $jobs) {
    $st = python -m client.cli status --job-id $id | ConvertFrom-Json
    $rs = python -m client.cli result --job-id $id | ConvertFrom-Json
    $res += [pscustomobject]@{ job_id = $id; status = $st; result = $rs }
}
$res | ConvertTo-Json -Depth 10 | Out-File -Encoding utf8 "$out/exp_resultados.json"
python -m client.cli summary | Out-File -Encoding utf8 "$out/exp_summary.json"
"EXP fin $(Get-Date -Format o)" | Tee-Object -Append $log
