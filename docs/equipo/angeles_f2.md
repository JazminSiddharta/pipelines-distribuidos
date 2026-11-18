# Bitácora — Fase 2, avance del baseline

- Integrante: Angeles Cano
- Fecha: 18 de noviembre de 2026
- Rama: angeles

## Actividades
Se creó benchmark/baseline.py para ejecutar secuencialmente
los 8 trabajos lineales del conjunto de referencia.
Utiliza expand_configs y make_job_id compartidos con el coordinador.
Guarda modelos, métricas y resumen en una carpeta por ejecución.

## Validación
- Plan sin entrenamiento: PLAN OK, 8 trabajos distintos.
- Ejecución real sobre los datos preparados: 8/8 DONE.
- Tiempo secuencial local observado: 21.579 segundos.
- Mejor configuración por RMSE de validación:
  Lasso, alpha=10, scaler=true, seed=42.
- RMSE de validación: 131.179286.
- R2 de validación: -0.330969.

## Interpretación y alcance
La ejecución secuencial funcionó.
El R2 negativo indica desempeño inferior al predictor constante
basado en la media del conjunto de validación.

El tiempo es preliminar: una ejecución local de 8 trabajos lineales.
No representa el baseline completo de 34 trabajos ni una medición
oficial comparable con Docker.

## Pendientes
- Confirmar entrega de los datos a la máquina de medición.
- Ampliar el baseline a MLP y CNN cuando estén disponibles
  sus implementaciones reales.
- Realizar las mediciones acordadas en condiciones equivalentes.

## Evidencia
angeles_f2_baseline_lineal.json y capturas de ejecución y métricas.

## Ampliacion del ejecutor
Se agrego seleccion de modelos mediante --models, validacion de
entradas y metricas, registro de errores y carpetas independientes
por ejecucion.

- Plan completo: 34 trabajos, verificado mediante --dry-run.
- Segunda prueba lineal: 8/8 DONE en 5.048 segundos.
- Ambos tiempos locales se conservan como pruebas preliminares;
  no constituyen mediciones oficiales en condiciones controladas.
- MLP y CNN siguen simulados en las versiones remotas revisadas.
  Su entrenamiento real no se ha validado.
- Evidencia: angeles_f2_baseline_lineal_v2.json.

La ampliacion permite planificar los tres modelos. Su ejecucion
completa queda pendiente de las implementaciones reales.
