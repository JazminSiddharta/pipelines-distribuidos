# Bitácora de experimentos

Datos: nuScenes v1.0-mini (10 escenas), partición por escena (`split v1`, `nuscenes-mini-v1.0-split-v1`), semilla 42.
Cada experimento se envía con `python -m client.cli submit --file <archivo>.json`; las métricas se leen con
`python -m client.cli result --job-id <job_id>` y el nodo con `python -m client.cli status --job-id <job_id>`.

---

## REF: conjunto de referencia (34 trabajos)
- ID: REF | archivos: `shared/examples/request_lineal_grid.json`, `request_reference_mlp.json`, `request_reference_cnn.json` | request_ids: _pendiente_
- Hipótesis: repartir los 34 trabajos entre varios nodos reduce el tiempo total frente a la ejecución secuencial, sin cambiar las métricas (tolerancia 0.1 %).
- Modelo y datos: lineal (8), MLP (18) y CNN (8); variables tabulares para lineal y MLP (target `num_lidar_pts`), recortes de imagen para la CNN.
- Configuración: la de `shared/reference_set.json`, semilla 42.
- Resultados: _pendiente_ (mejor configuración por modelo con `client.cli best`, tiempos del reporte de medición)
- Conclusión: _pendiente_

## EXP-01: ¿importa normalizar en Ridge?
- ID: EXP-01 | archivo: `experiments/exp01_normalizar.json` | job_ids: _pendiente_
- Hipótesis: con Ridge, sin normalizar la penalización afecta distinto a variables de distinta escala; esperamos peor RMSE sin normalizar.
- Modelo y datos: regresión lineal (Ridge), variables tabulares, target `num_lidar_pts`.
- Configuración: `regularizer` ridge, `alpha` 1, `scaler` en [true, false], semilla 42.
- Resultados: _pendiente_ (rmse_val, r2_val, rmse_test, r2_test, train_seconds, nodo)
- Conclusión: _pendiente_

## EXP-02: otra variable objetivo (velocidad)
- ID: EXP-02 | archivos: `experiments/exp02_velocidad_lineal.json`, `experiments/exp02_velocidad_mlp.json` | job_ids: _pendiente_
- Hipótesis: la velocidad es difícil de predecir con estas variables; ambos modelos tendrán R² bajo y el MLP quizá un poco mejor.
- Modelo y datos: regresión lineal (Ridge) y MLP, variables tabulares, target `speed`.
- Configuración: lineal `ridge`, `alpha` 1, `scaler` true; MLP `hidden_layers` [64, 32], `learning_rate` 0.001, `epochs` 50, `scaler` true; semilla 42.
- Resultados: _pendiente_
- Conclusión: _pendiente_

## EXP-03: arquitectura de la CNN (2 contra 3 capas)
- ID: EXP-03 | archivo: `experiments/exp03_cnn_capas.json` | job_ids: _pendiente_
- Hipótesis: 3 capas convolucionales mejoran la exactitud pero tardan más en entrenar.
- Modelo y datos: CNN sobre recortes de imagen, 3 clases (vehiculo, peaton, otros).
- Configuración: `conv_layers` en [2, 3], `filters` 8, `image_size` 32, `learning_rate` 0.001, `epochs` 15 (ajustar al valor calibrado en F3), semilla 42.
- Resultados: _pendiente_ (acc_val, acc_test, matriz de confusión, train_seconds, nodo)
- Conclusión: _pendiente_
