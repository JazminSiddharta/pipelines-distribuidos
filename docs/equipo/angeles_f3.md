# Bitácora — Fase 3: baseline completo

- Integrante: Angeles Cano
- Fecha: 22 de noviembre de 2026
- Rama: angeles
- Commit usado: b781b5f
- Alcance: validacion secuencial local; no medicion oficial.

## Actividades y resultados
- Datos verificados: DATOS OK.
- Suite de pruebas: 70 passed.
- Plan verificado: 34 trabajos.
- Ejecucion: python -m benchmark.baseline --models lineal mlp cnn
- Resultado: 34/34 DONE (8 lineales, 18 MLP y 8 CNN).
- Tiempo secuencial local: 1402.297 segundos.
- CNN configuradas con 50 epocas en shared/reference_set.json.

## Mejor CNN por exactitud de validacion
- job_id: job_b811c687deefa929
- filters: 16
- image_size: 64
- conv_layers: 2
- epochs: 50
- learning_rate: 0.001
- seed: 42
- acc_val: 0.822151
- acc_test: 0.590032
- train_seconds: 281.744

## Matriz de confusion de prueba
Filas: clase real. Columnas: prediccion.
Orden: vehiculo, peaton, otros.

| Real / Prediccion | vehiculo | peaton | otros |
|---|---:|---:|---:|
| vehiculo | 344 | 11 | 35 |
| peaton | 190 | 23 | 19 |
| otros | 0 | 0 | 0 |

## Interpretacion
La CNN obtuvo 82.22% de exactitud en validacion y 59.00% en prueba.
En prueba identifico correctamente 344 de 390 vehiculos y
23 de 232 peatones. La mayoria de los peatones se clasificaron
como vehiculos. No hay ejemplos reales de otros en prueba,
por lo que no se puede evaluar su recuperacion en ese conjunto.

## Evidencia
- docs/equipo/angeles_f3_baseline_34.json
- Captura de BASELINE OK: 34/34.
- Captura de las metricas de la mejor CNN.

## Pendientes
Mediciones oficiales en la computadora de Juan Pablo,
comparacion con ejecuciones distribuidas y verificacion
de equivalencia de metricas para los 34 trabajos.

## Comparacion oficial: baseline frente a T1

Mediciones realizadas por Juan Pablo en la maquina acordada.
Conjunto de referencia: 34 trabajos (8 lineales, 18 MLP y 8 CNN).

| Indicador | Baseline secuencial | T1 distribuido |
|---|---:|---:|
| Tiempo total (s) | 609.044576368 | 217.2979973 |
| Trabajos DONE | 34/34 | 34/34 |
| Trabajos FAILED | 0 | 0 |
| Nodos trabajadores | No aplica | 4 |
| Reasignaciones | No aplica | 0 |

- Speedup = T_seq / T_par = 2.8028; aproximadamente 2.80x.
- Eficiencia respecto a 4 nodos = speedup / 4 = 70.07%.
- Reduccion del tiempo respecto al baseline: 64.32%.
- T1 termino sin trabajos pendientes ni en ejecucion.
- Memoria maxima observada en las muestras de docker stats:
  1.016 GiB de un limite de 1.5 GiB en node3.

### Condiciones e interpretacion

Segun lo reportado por Juan Pablo, las mediciones oficiales usan
OMP_NUM_THREADS=1, OPENBLAS_NUM_THREADS=1 y MKL_NUM_THREADS=1.
Cada nodo tiene un limite de 2 CPU y 1.5 GiB de memoria.

La medicion previa reportada con 16 hilos obtuvo 682.7 s secuenciales
y 471.9 s distribuidos (speedup aproximado de 1.45x), con cuatro
reasignaciones por timeout. Se conserva como antecedente separado,
porque las condiciones de ejecucion cambiaron.

Limitar los hilos redujo la sobresuscripcion de CPU observada por
el equipo. Los resultados actuales muestran una mejora de tiempo,
pero la equivalencia de metricas requiere comparar los resultados
individuales de los 34 trabajos.

Los valores corresponden a las ejecuciones documentadas; no se
presentan como promedios de varias repeticiones.
El tiempo local preliminar de 1402.297 s se conserva como antecedente
y no se utiliza para calcular el speedup oficial.

### Fuentes oficiales

- docs/equipo/baseline_oficial/summary.json
- docs/equipo/t1/t1_summary.json
- docs/equipo/t1/t1_jobs.json
- docs/equipo/t1/t1_log.txt
- docs/equipo/t1/run_t1.ps1

### Actualizacion de pendientes

La medicion oficial y la tabla comparativa quedan documentadas.
Sigue pendiente obtener los resultados individuales de T1,
ejecutar compare_metrics y compartir su salida con Abigail.

## Verificacion final de equivalencia de metricas

- Resultado: COMPARE_METRICS PASS.
- Trabajos coincidentes: 34/34 (8 lineales, 18 MLP y 8 CNN).
- Diferencias: 0.
- Tolerancia absoluta y relativa: 0.
- Se verificaron job_id, estado DONE, modelo, configuracion y metricas.
- Se excluyo train_seconds de la comparacion.
- Comparador: benchmark/compare_metrics.py.
- Evidencia: docs/equipo/angeles_f3_compare_metrics.json.
- Baseline: docs/equipo/baseline_oficial/summary.json.
- Resultados distribuidos: docs/equipo/t1_metricas/t1_metricas.json.

Los resultados distribuidos provienen de la nueva corrida de verificacion
reportada por Juan Pablo en 407.8 s. Esta evidencia confirma equivalencia
con el baseline para esa corrida; no recupera las metricas originales
de la ejecucion oficial de 217.2979973 s.

La tabla de rendimiento conserva los tiempos oficiales de 609.044576368 s
y 217.2979973 s, con speedup de 2.80x y eficiencia de 70.07%.

Con esta verificacion se resuelve el pendiente de comparacion de metricas
indicado anteriormente en esta bitacora.
