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
