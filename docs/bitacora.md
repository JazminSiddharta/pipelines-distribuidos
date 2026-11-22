# Bitácora de experimentos

Datos: nuScenes v1.0-mini (10 escenas), partición por escena (`split v1`, `nuscenes-mini-v1.0-split-v1`), semilla 42.
Cada experimento se envía con `python -m client.cli submit --file <archivo>.json`; las métricas se leen con
`python -m client.cli result --job-id <job_id>` y el nodo con `python -m client.cli status --job-id <job_id>`.

---

## REF: conjunto de referencia (34 trabajos)
- ID: REF | archivos: `shared/examples/request_lineal_grid.json`, `request_reference_mlp.json`, `request_reference_cnn.json` | request_ids: `req_7090d90af1cc` (lineal), `req_8c3aa87641d1` (mlp), `req_01a19e9930a2` (cnn)
- Hipótesis: repartir los 34 trabajos entre varios nodos reduce el tiempo total frente a la ejecución secuencial, sin cambiar las métricas (tolerancia 0.1 %).
- Modelo y datos: lineal (8), MLP (18) y CNN (8); variables tabulares para lineal y MLP (target `num_lidar_pts`), recortes de imagen para la CNN.
- Configuración: la de `shared/reference_set.json`, semilla 42.
- Resultados (medición oficial, 22-nov-2026, PC de JP, nodos de 2 CPU y 1.5 GB, 1 hilo por proceso):
  | | Tiempo | Detalle |
  |---|---|---|
  | Secuencial (1 nodo) | **T_seq = 609.0 s** | 34/34 DONE (`docs/equipo/baseline_oficial/summary.json`) |
  | Distribuido (4 nodos) | **T_par = 217.3 s** | 34 DONE, 0 FAILED, 0 reasignados, todos en 1 intento (`docs/equipo/t1/`) |
  | **Speedup** | **2.80x** | eficiencia 70 % con 4 nodos |

  Mejor configuración por modelo (criterio: validación):
  | Modelo | job_id | Configuración | Validación | Prueba |
  |---|---|---|---|---|
  | Lineal | `job_ccfe62457359a3ac` | lasso, alpha 10, scaler true | RMSE 131.18, R² -0.331 | RMSE 169.15, R² -0.257 |
  | MLP | `job_93c19f099e875345` | [128, 64], lr 0.01, 100 épocas | RMSE 60.13, R² 0.720 | RMSE 55.97, R² 0.862 |
  | CNN | `job_550297ed029c40dd` / `job_b811c687deefa929` (empate) | 16 filtros, lr 0.001, 32 px / 64 px | acc 0.822 | acc 0.587 / 0.590 |

  Primera medición (sin limitar hilos): T_seq 682.7 s, T_par 471.9 s, speedup 1.45x, con 4 reasignaciones por timeout (`docs/equipo/*_v1_16hilos/`).
- Conclusión: se confirma la hipótesis. Con 4 nodos el tiempo baja de 609.0 s a 217.3 s (2.80x). No llega a 4x porque cada nodo corre un solo CNN a la vez y los CNN de 64 px tardan ~1–2 min cada uno. Las métricas no cambian entre la ejecución secuencial y la distribuida: los mismos job_id dan valores idénticos (por ejemplo `job_987f457c` y `job_d622729a`, comparados en EXP-01 y EXP-03). Hallazgo: sin `OMP_NUM_THREADS=1` (y OpenBLAS/MKL), cada proceso abría hilos para las 16 CPUs de la máquina y no para las 2 del contenedor, se saturaba el CPU y hubo reasignaciones por timeout. Con un hilo por proceso, el speedup pasó de 1.45x a 2.80x.

## EXP-01: ¿importa normalizar en Ridge?
- ID: EXP-01 | archivo: `experiments/exp01_normalizar.json` | request_id: `req_b8de243f4f7f` | job_ids: `job_987f457c98b41bce` (scaler true), `job_7c5682be99aafc8d` (scaler false)
- Hipótesis: con Ridge, sin normalizar la penalización afecta distinto a variables de distinta escala; esperamos peor RMSE sin normalizar.
- Modelo y datos: regresión lineal (Ridge), variables tabulares, target `num_lidar_pts`.
- Configuración: `regularizer` ridge, `alpha` 1, `scaler` en [true, false], semilla 42.
- Resultados:
  | scaler | rmse_val | r2_val | rmse_test | r2_test | train_seconds | nodo |
  |---|---|---|---|---|---|---|
  | true | 141.875 | -0.5569 | 196.159 | -0.6904 | 0.80 | node3 |
  | false | 141.871 | -0.5568 | 196.128 | -0.6899 | 0.82 | node3 |
- Conclusión: se rechaza la hipótesis. Normalizar casi no cambia nada (la diferencia de RMSE es menor a 0.02 %). Lo más probable es que, con ~18 mil filas, una penalización de alpha 1 sea muy pequeña frente al error de los datos, así que la escala de las variables apenas influye. El R² negativo es el mismo en las dos variantes y viene de la cola larga de `num_lidar_pts`, no de la normalización.

## EXP-02: otra variable objetivo (velocidad)
- ID: EXP-02 | archivos: `experiments/exp02_velocidad_lineal.json`, `experiments/exp02_velocidad_mlp.json` | request_ids: `req_a88bbf1ae061` (lineal), `req_8f00f46cebbe` (mlp) | job_ids: `job_aef6142a34cf6e8c` (lineal), `job_c436123f762c8dda` (mlp)
- Hipótesis: la velocidad es difícil de predecir con estas variables; ambos modelos tendrán R² bajo y el MLP quizá un poco mejor.
- Modelo y datos: regresión lineal (Ridge) y MLP, variables tabulares, target `speed`.
- Configuración: lineal `ridge`, `alpha` 1, `scaler` true; MLP `hidden_layers` [64, 32], `learning_rate` 0.001, `epochs` 50, `scaler` true; semilla 42.
- Resultados:
  | Modelo | rmse_val | r2_val | rmse_test | r2_test | train_seconds | nodo |
  |---|---|---|---|---|---|---|
  | Lineal (ridge) | 4.374 | 0.127 | 2.881 | 0.086 | 0.99 | node4 |
  | MLP [64, 32] | 4.360 | 0.133 | 3.271 | -0.178 | 4.62 | node1 |
- Conclusión: se confirma la primera parte de la hipótesis: con estas variables (tamaño, distancia, visibilidad, puntos de lidar y radar, categoría) la velocidad casi no se puede predecir; ambos modelos explican menos del 15 % de la varianza. El MLP no es mejor: en validación empata con el lineal y en prueba es peor (R² negativo), lo que indica que no generaliza a las escenas de prueba. Con estas variables conviene el modelo lineal para la velocidad.

## EXP-03: arquitectura de la CNN (2 contra 3 capas)
- ID: EXP-03 | archivo: `experiments/exp03_cnn_capas.json` | request_id: `req_0473355499b6` | job_ids: `job_d622729ac3b99398` (2 capas), `job_564f76c85ba67a53` (3 capas)
- Hipótesis: 3 capas convolucionales mejoran la exactitud pero tardan más en entrenar.
- Modelo y datos: CNN sobre recortes de imagen, 3 clases (vehiculo, peaton, otros).
- Configuración: `conv_layers` en [2, 3], `filters` 8, `image_size` 32, `learning_rate` 0.001, `epochs` 50, semilla 42.
- Resultados:
  | conv_layers | acc_val | acc_test | train_seconds | nodo |
  |---|---|---|---|---|
  | 2 | 0.790 | 0.555 | 19.4 | node4 |
  | 3 | 0.726 | 0.603 | 21.2 | node3 |

  Matrices de confusión en prueba (filas = clase real vehículo, peatón, otros; columnas = predicción):
  - 2 capas: `[[332, 5, 53], [183, 13, 36], [0, 0, 0]]` → acierta 13 de 232 peatones.
  - 3 capas: `[[321, 14, 55], [139, 54, 39], [0, 0, 0]]` → acierta 54 de 232 peatones.
- Conclusión: resultado mixto. La tercera capa tarda ~9 % más (21.2 s contra 19.4 s), como se esperaba. En validación es peor (0.726 contra 0.790), pero en prueba es mejor (0.603 contra 0.555), sobre todo porque reconoce cuatro veces más peatones. Con un solo valor de semilla y pocas escenas no se puede concluir que una arquitectura sea mejor. Ambas confunden mucho a los peatones con vehículos, y la partición de prueba no tiene objetos de la clase "otros" (fila en ceros).
