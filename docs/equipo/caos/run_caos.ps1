# Pruebas oficiales de resiliencia T2-T6 (tests/chaos.py de Enrique)
# Uso (raiz del repo, .venv activo):
#   powershell -ExecutionPolicy Bypass -File .\docs\equipo\caos\run_caos.ps1
$out = "docs/equipo/caos"
"CAOS inicio $(Get-Date -Format o)" | Tee-Object "$out/caos_resumen.txt"

$escenarios = @(
    @{ n = "T2_T3_repetido";    a = @("repetido") },
    @{ n = "T4_T3_nodo";        a = @("nodo", "--file", "shared/examples/request_cnn_single.json") },
    @{ n = "T5_lento";          a = @("lento", "--timeout-scale", "0.1") },
    @{ n = "T6_T3_coordinador"; a = @("coordinador") }
)

foreach ($e in $escenarios) {
    "=== $($e.n) $(Get-Date -Format o) ===" | Tee-Object -Append "$out/caos_resumen.txt"
    python -m tests.chaos @($e.a) --no-build 2>&1 | Tee-Object "$out/$($e.n).txt"
    "exit code: $LASTEXITCODE" | Tee-Object -Append "$out/caos_resumen.txt"
    docker compose logs coordinator 2>&1 | Out-File -Encoding utf8 "$out/$($e.n)_coordinator.log"
}
"CAOS fin $(Get-Date -Format o)" | Tee-Object -Append "$out/caos_resumen.txt"
