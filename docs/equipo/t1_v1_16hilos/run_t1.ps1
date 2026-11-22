# T1 - benchmark distribuido (34 trabajos de referencia, 4 nodos)
# Uso (desde la raiz del repo con .venv activo):  .\docs\equipo\t1\run_t1.ps1
$ErrorActionPreference = "Continue"
$out = "docs/equipo/t1"
$log = "$out/t1_log.txt"
"T1 inicio $(Get-Date -Format o)" | Tee-Object $log

docker compose down -v 2>&1 | Tee-Object -Append $log
docker compose up -d 2>&1 | Tee-Object -Append $log

# Esperar a que los 4 nodos esten UP
for ($i = 0; $i -lt 60; $i++) {
    Start-Sleep 2
    $s = python -m client.cli summary 2>$null | ConvertFrom-Json
    $up = @($s.nodes | Where-Object { $_.state -eq "UP" }).Count
    "nodos UP: $up" | Tee-Object -Append $log
    if ($up -ge 4) { break }
}

$t0 = Get-Date
"T1 submit $(Get-Date -Format o)" | Tee-Object -Append $log
python -m client.cli submit --file shared/examples/request_lineal_grid.json   | Tee-Object -Append $log
python -m client.cli submit --file shared/examples/request_reference_mlp.json | Tee-Object -Append $log
python -m client.cli submit --file shared/examples/request_reference_cnn.json | Tee-Object -Append $log

$n = 0
do {
    Start-Sleep 2
    $s = python -m client.cli summary | ConvertFrom-Json
    $el = [math]::Round(((Get-Date) - $t0).TotalSeconds, 1)
    "[$el s] $($s.done) DONE, $($s.failed) FAILED, $($s.pending) pend, $($s.running) corriendo, reasig $($s.reassigned)" | Tee-Object -Append $log
    if ($n % 15 -eq 0) {
        "--- docker stats @ $el s ---" | Add-Content $log
        docker stats --no-stream --format "{{.Name}} CPU={{.CPUPerc}} MEM={{.MemUsage}} ({{.MemPerc}})" | Add-Content $log
    }
    $n++
} while ($s.pending + $s.running -gt 0)

$tpar = ((Get-Date) - $t0).TotalSeconds
"T_par = $tpar s" | Tee-Object -Append $log
python -m client.cli summary | Tee-Object "$out/t1_summary.json"
python -m client.cli list | Out-File -Encoding utf8 "$out/t1_jobs.json"
docker compose logs coordinator | Out-File -Encoding utf8 "$out/t1_coordinator.log"
"T1 fin $(Get-Date -Format o)" | Tee-Object -Append $log
