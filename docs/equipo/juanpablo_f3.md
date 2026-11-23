# Bitácora — Fase 3, mediciones oficiales, resiliencia y experimentos

- Integrante: Juan Pablo Villagrán
- Fecha: 22 de noviembre de 2026
- Rama: juanpablo
- Equipo de medición: PC de JP (16 CPU lógicas, Docker con 7.6 GB), nodos con `NODE_CPUS=2.0` y `NODE_MEM=1536m`

## Actividades
1. Prueba previa del clúster con datos reales (20-nov): matar `node2` provocó NODE_DOWN y reasignación correcta. Encontré tres problemas que reporté al equipo: timeouts demasiado cortos (el Lasso alpha 0.01 terminaba en FAILED), hilos de entrenamiento que seguían corriendo después de cancelados ("zombis") y que un trabajo en FAILED no se reintenta al reenviar el grid. Se corrigieron con los nuevos timeouts (lineal 180 s, mlp 600 s) y el `multiprocessing` de Enrique.
2. Baseline secuencial oficial de los 34 trabajos dentro de `node1`. Para que corriera fue necesario montar `benchmark/` y `coordinator/` en el contenedor (no están en la imagen del nodo) y pasar `--models lineal mlp cnn`, `--data-dir /data` y `--out /app/docs/equipo/...`.
3. Benchmark distribuido T1 con 4 nodos (script `docs/equipo/t1/run_t1.ps1`).
4. Hallazgo de contención de hilos: en la primera medición, OpenBLAS y PyTorch abrían hilos para las 16 CPUs de la máquina en cada proceso. Se agregó `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS` y `MKL_NUM_THREADS = 1` en `docker-compose.yml` (`&node-env`) y se repitieron baseline y T1.
5. Pruebas de resiliencia T2–T6 con `tests/chaos.py` (script `docs/equipo/caos/run_caos.ps1`).
6. Experimentos EXP-01..03 en el clúster (script `docs/equipo/exp/run_exp.ps1`) y llenado del Apéndice B en `docs/bitacora.md`.
7. T1 repetido con exportación de métricas de los 34 trabajos para `compare_metrics` (script `docs/equipo/t1_metricas/run_t1_metricas.ps1`). Las métricas de la corrida oficial se perdieron con el `down -v` de T2–T6.
8. T7 (reanudación desde checkpoint) y T9 (circuit breaker), script `docs/equipo/caos/run_t7_t9.ps1`.

## Resultados
| Medición | Sin limitar hilos | Con 1 hilo por proceso (oficial) |
|---|---|---|
| T_seq (1 nodo) | 682.7 s | **609.0 s** |
| T_par (4 nodos) | 471.9 s | **217.3 s** |
| Speedup | 1.45x | **2.80x** (eficiencia 70 %) |
| T1 | 34 DONE, 4 reasignaciones por timeout | **34 DONE, 0 FAILED, 0 reasignados** |
| RAM máxima por nodo | ~890 MiB | 1.02 GiB de 1.5 GiB |

| Prueba | Resultado |
|---|---|
| T2 + T3 (petición repetida) | CAOS OK |
| T4 + T3 (docker kill node2 con un CNN en curso) | CAOS OK: NODE_DOWN, 1 reasignado, el CNN terminó en el intento 2 |
| T5 (nodo lento, TIMEOUT_SCALE=0.1) | CAOS OK: 4 reasignados, 4 resultados tardíos descartados |
| T6 + T3 (reinicio del coordinador) | CAOS OK: no se perdió ningún DONE |
| T7 (reanudación desde checkpoint) | OK: se mató `node2` con `job_24d9fdf9be398e6b` en la época 10; `node1` registró "resumiendo desde epoca 10 de 50 (intento 2, nodo node1)" y terminó DONE |
| T9 (circuit breaker) | OK: un trabajo con `regularizer: "invalido"` falló 3 veces seguidas en `node1` → breaker OPEN, nodo DEGRADED, trabajo FAILED tras 3 intentos |

Comparación de métricas (`docs/equipo/t1_metricas/t1_metricas.json` contra `baseline_oficial/summary.json`): los 34 job_id coinciden y las métricas son idénticas (0 diferencias), todos DONE en 1 intento. Esa corrida tardó 407.8 s porque la PC no estaba libre; no se usa como tiempo oficial (el oficial es 217.3 s).

- EXP-01: normalizar casi no cambia Ridge (diferencia < 0.02 %).
- EXP-02: la velocidad casi no se puede predecir (R² < 0.15); el MLP no supera al lineal.
- EXP-03: 3 capas tarda ~9 % más; peor en validación y mejor en prueba (reconoce más peatones). No concluyente.

## Observaciones
- Con `request_cnn_single.json` la prueba T4 puede fallar si el único CNN cae en `node1` (no hay trabajo que matar en `node2`); se corrió con `request_reference_cnn.json` (8 CNN).
- El estado DEGRADED no aparece en los escenarios de `tests/chaos.py`; se provocó aparte en T9 con `docs/equipo/caos/request_breaker.json`.
- El breaker se queda abierto 30 s (`BREAKER_OPEN_S`) y luego pasa a HALF_OPEN.
- Las métricas son idénticas entre la ejecución secuencial y la distribuida para los mismos job_id.

## Evidencia
- `docs/equipo/baseline_oficial/`, `docs/equipo/t1/` (mediciones oficiales)
- `docs/equipo/baseline_v1_16hilos/`, `docs/equipo/t1_v1_16hilos/` (primera medición)
- `docs/equipo/caos/` (salidas, logs del coordinador y capturas del dashboard)
- `docs/equipo/exp/` (resultados de EXP-01..03)
- `docs/equipo/t1_metricas/` (métricas de los 34 trabajos de T1)
