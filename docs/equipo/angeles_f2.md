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

## Validacion con MLP real integrado
Se ejecuto el baseline secuencial con datos reales mediante:
python -m benchmark.baseline --models lineal mlp

- Resultado: 26/26 trabajos completados (8 lineales y 18 MLP).
- Tiempo local preliminar: 310.455 segundos.
- Demo del MLP: DETERMINISTA OK y REANUDACION OK.
- Configuraciones seleccionadas por menor RMSE de validacion.

### Mejor modelo lineal
Lasso, alpha=10, scaler=true.
- RMSE val: 131.179286.
- R2 val: -0.330969.
- RMSE test: 169.147717.
- R2 test: -0.256906.

### Mejor MLP
hidden_layers=[128,64], learning_rate=0.001,
epochs=100, scaler=true.
- RMSE val: 65.040563.
- R2 val: 0.672806.
- RMSE test: 60.262709.
- R2 test: 0.840461.

El MLP obtuvo menor error que el modelo lineal en validacion
y prueba para estas configuraciones y particiones.

Evidencia: angeles_f2_baseline_lineal_mlp.json.
La CNN real y el baseline completo de 34 trabajos siguen pendientes.
Esta ejecucion no constituye una medicion oficial en Docker.
