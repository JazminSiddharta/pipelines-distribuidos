# T7 (reanudacion desde checkpoint) y T9 (circuit breaker -> DEGRADED)
# Uso (raiz del repo, .venv activo, Docker Desktop abierto):
#   powershell -ExecutionPolicy Bypass -File .\docs\equipo\caos\run_t7_t9.ps1
$out = "docs/equipo/caos"

# ---------------- T7 ----------------
$log = "$out/T7_log.txt"
"T7 inicio $(Get-Date -Format o)" | Tee-Object $log
docker compose down -v 2>&1 | Out-Null
docker compose up -d coordinator node1 node2 dashboard 2>&1 | Out-Null
for ($i = 0; $i -lt 60; $i++) {
    Start-Sleep 2
    $s = python -m client.cli summary 2>$null | ConvertFrom-Json
    if (@($s.nodes | Where-Object { $_.state -eq "UP" }).Count -ge 2) { break }
}
python -m client.cli submit --file shared/examples/request_reference_cnn.json | Tee-Object -Append $log

# Esperar a que un CNN en node2 lleve >= 10 epocas (ya hay checkpoint) y matar node2
$victima = $null
for ($i = 0; $i -lt 300; $i++) {
    Start-Sleep 1
    $r = python -m client.cli list --state RUNNING | ConvertFrom-Json
    $v = $r.jobs | Where-Object { $_.node_id -eq "node2" -and $_.epoch -ge 10 } | Select-Object -First 1
    if ($v) { $victima = $v.job_id; "victima $victima en node2, epoca $($v.epoch) de $($v.total_epochs)" | Tee-Object -Append $log; break }
}
docker compose kill node2 2>&1 | Out-Null
"node2 muerto (docker kill) $(Get-Date -Format o)" | Tee-Object -Append $log

# Esperar a que la victima termine en node1
do {
    Start-Sleep 3
    $st = python -m client.cli status --job-id $victima | ConvertFrom-Json
    "  $victima -> $($st.state) intento $($st.attempts) nodo $($st.node_id) epoca $($st.epoch)/$($st.total_epochs)" | Tee-Object -Append $log
} while ($st.state -ne "DONE" -and $st.state -ne "FAILED")

docker compose logs node1 | Out-File -Encoding utf8 "$out/T7_node1.log"
docker compose logs coordinator | Out-File -Encoding utf8 "$out/T7_coordinator.log"
"--- lineas de reanudacion en node1 ---" | Tee-Object -Append $log
Select-String -Path "$out/T7_node1.log" -Pattern "resumiendo" | ForEach-Object { $_.Line } | Tee-Object -Append $log
"T7 fin $(Get-Date -Format o)" | Tee-Object -Append $log

# ---------------- T9 ----------------
$log = "$out/T9_log.txt"
"T9 inicio $(Get-Date -Format o)" | Tee-Object $log
docker compose down -v 2>&1 | Out-Null
docker compose up -d coordinator node1 dashboard 2>&1 | Out-Null
for ($i = 0; $i -lt 60; $i++) {
    Start-Sleep 2
    $s = python -m client.cli summary 2>$null | ConvertFrom-Json
    if (@($s.nodes | Where-Object { $_.state -eq "UP" }).Count -ge 1) { break }
}
python -m client.cli submit --file docs/equipo/caos/request_breaker.json | Tee-Object -Append $log
$abierto = $false
for ($i = 0; $i -lt 120; $i++) {
    Start-Sleep 2
    $s = python -m client.cli summary | ConvertFrom-Json
    $n = $s.nodes | Where-Object { $_.node_id -eq "node1" }
    "[$($i*2) s] node1 estado=$($n.state) breaker=$($n.breaker) failed=$($s.failed) pend=$($s.pending)" | Tee-Object -Append $log
    if ($n.breaker -eq "OPEN") { $abierto = $true; break }
}
python -m client.cli summary | Out-File -Encoding utf8 "$out/T9_summary.json"
python -m client.cli list | Out-File -Encoding utf8 "$out/T9_jobs.json"
docker compose logs coordinator | Out-File -Encoding utf8 "$out/T9_coordinator.log"
docker compose logs node1 | Out-File -Encoding utf8 "$out/T9_node1.log"
"breaker abierto: $abierto" | Tee-Object -Append $log
"T9 fin $(Get-Date -Format o)" | Tee-Object -Append $log
