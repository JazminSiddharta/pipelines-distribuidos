# BITACORA DE ESTUDIO - FASE 3 (Abigail: Pipelines de ML y Determinismo)

## 1. Calibracion de epochs de la CNN y PR a shared/reference_set.json

**Que se hizo:**
Con los tiempos medidos en Docker por Itzel (NODE_CPUS=2.0) se fijo epochs=50 para
los 8 trabajos CNN: la pesada (16 filtros, 64 px) tardo 169.8 s y 185.1 s con
NODE_MEM=1536m (pico de 639.9 MiB). Se descarto 120 epocas porque con 4 nodos
compitiendo por CPU no habria margen. Se cambio cnn.base_config.epochs de 15 a 50,
se verifico con coordinator.tools.expand_reference que siguen siendo 34 trabajos y
se aviso con CAMBIO EN SHARED:. Jazmin integro el PR a main.

**Por que se hizo (para la presentacion):**
El job_id es un hash de la configuracion, asi que cambiar epochs cambio los job_id de
los 8 CNN; por eso se aviso a Angeles (baseline) y a Juan Pablo (JSON de ejemplo)
antes de medir. La guia pide que al menos un trabajo CNN dure mas de un minuto; la
pesada lo cumple. La ligera (~25 s con 50 epocas) queda por debajo, y se documenta.
Mi estimacion inicial desde mi laptop (8.4 s por epoca) fue pesimista; la medicion
en Docker fue la confiable.

## 2. Analisis del Lasso (alpha=0.01) y decision de no tocar lineal.py

**Que se hizo:**
En la prueba del cluster un Lasso termino FAILED por timeout de 60 s. Aislado, en mi
maquina, tardo 14.7 s con datos reales. Juan Pablo midio despues en su equipo: 79.5 s
con hilos sin limitar y 1.3 s con OMP/OPENBLAS/MKL_NUM_THREADS=1. Mi primera
explicacion (nodo saturado) era parcial: la causa precisa es que OpenBLAS abre hilos
para los 16 CPUs de la maquina y no para los 2 del contenedor.

**Por que se hizo (para la presentacion):**
No se modifico lineal.py: cambiar tol o max_iter habria alterado las metricas de los
26 resultados ya medidos. La solucion fue de sistema (limite de hilos en
docker-compose, timeouts lineal 180 s / mlp 600 s y cancelacion real en el nodo).
Este hallazgo llevo el speedup de 1.45x a 2.80x.

## 3. Revision de EXP-01..03 (bitacora de experimentos, Apendice B)

**EXP-01, normalizar en Ridge:** RMSE val 141.875 (scaler true) vs 141.871 (false).
Diferencia menor a 0.02 %, hipotesis rechazada. Con alpha=1 y ~12 mil filas la
penalizacion es pequena, por eso la escala apenas influye. El R2 negativo viene de la
cola larga de num_lidar_pts, no de la normalizacion.

**EXP-02, target speed:** Lineal: R2 val 0.127, R2 test 0.086. MLP: R2 val 0.133,
R2 test -0.178. Con estas variables la velocidad casi no se puede predecir y el MLP
no generaliza a las escenas de prueba, asi que conviene el lineal.
Filas descartadas por speed nulo: 30 de 18,538 (0.16 %), por lo que EXP-02 uso 18,508
filas en total; efecto despreciable. speed tambien tiene cola larga (mediana 0.14,
media 1.51, maximo 31.2: la mayoria de los objetos esta casi quieta), lo que ayuda a
explicar el R2 bajo.
Reproduccion local: ejecute el lineal con target speed (ridge, alpha 1, scaler true) y
obtuve rmse_val 4.374, r2_val 0.127, rmse_test 2.881, r2_test 0.086, identico a lo
reportado por Juan Pablo.

**EXP-03, conv_layers 2 vs 3:** acc_val 0.790 vs 0.726; acc_test 0.555 vs 0.603;
tiempo 19.4 s vs 21.2 s (~9 % mas). La tercera capa reconoce mas peatones en prueba
(54 de 232 contra 13), pero con una sola semilla y pocas escenas no se puede concluir
que una arquitectura sea mejor. Ninguna de las dos supera la exactitud de predecir
siempre "vehiculo" (390/622 = 0.627).
Verificacion local: conv_layers=3 con image_size=32 corre sin errores (32->16->8->4).

## 4. Revision de metricas baseline vs distribuido

Comparacion de metricas: Juan Pablo repitio T1 en el cluster (4 nodos) y exporto los
34 resultados con GetResult (docs/equipo/t1_metricas/t1_metricas.json). Al compararlos
contra baseline_oficial/summary.json, los 34 job_id dan metricas identicas (0
diferencias). Esto confirma el determinismo de los tres pipelines. Como los
metrics.json de la corrida T1 original se borraron al limpiar volumenes para T2-T6,
no se uso un re-run propio. Nota: python -m benchmark.compare_metrics aun no esta en
main, por lo que la comparacion se hizo directamente sobre los JSON.
Reanudacion (T7): el log muestra "resumiendo desde epoca 10 de 50" tras matar node2,
con lo que el checkpoint de los pipelines funciona dentro del sistema.

## 5. Hallazgos para el reporte

- num_lidar_pts tiene cola larga (mediana 4, maximo 10,032 en train contra 1,136 en
  val); por eso los R2 de lineal y MLP son bajos o negativos. Se mantuvo la escala
  original por decision del equipo.
- La clase "otros" no aparece en test: la fila correspondiente de la matriz de
  confusion es cero.
- acc_test de la CNN queda por debajo de la linea base de la clase mayoritaria.