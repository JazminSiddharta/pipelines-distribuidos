# Bitácora de Fase 3 — Jazmín Siddartha Pérez Montero
**Rol:** Líder Técnica y Responsable del Coordinador (`coordinator/`, `shared/`)

---

## 1. Actividades técnicas realizadas en Fase 3

### 1.1 Parametrización dinámica de tiempos límite (`TIMEOUT_SCALE`)
* **Archivos modificados:** `coordinator/db.py` (`pull_job` y `sweep_timeouts_and_nodes`), `coordinator/tests/test_coordinator_f2.py`.
* **Implementación:** Se incorporó la lectura dinámica de la variable de entorno `TIMEOUT_SCALE` (valor por defecto `1.0`) para escalar proporcionalmente los umbrales base definidos en `JOB_TIMEOUT_S`.
* **Propósito:** Permitir la aceleración controlada de la prueba de expiración por tiempo (**T5**, e.g., `TIMEOUT_SCALE=0.1`) en Docker Compose sin alterar las constantes nominales de producción.
* **Validación:** Se añadió la prueba de integración `test_timeout_scale_reassignment_and_late_result_discarded`, elevando la suite del Coordinador a **7 pruebas aprobadas (`7 passed`)** y verificando la reasignación (`attempt=2`) junto con el descarte de entregas tardías (`duplicates_discarded`).

### 1.2 Calibración de timeouts operativos bajo carga concurrente (`JOB_TIMEOUT_S`)
* **Archivo modificado:** `shared/constants.py` y `coordinator/tests/test_coordinator_f2.py`.
* **Diagnóstico:** Durante las primeras pruebas de integración en Docker con datos reales, se observó que ejecutar múltiples trabajadores concurrentes sobre contenedores restringidos a `NODE_CPUS=2.0` incrementaba la latencia de modelos lineales (`Lasso`) y redes `MLP`, disparando reasignaciones prematuras con los umbrales iniciales (`60 s` y `300 s`).
* **Resolución:** Se preservaron intactos los hiperparámetros de `lineal.py` (para mantener validez comparativa con el *baseline*) y se ajustaron los tiempos límite en `JOB_TIMEOUT_S` a:
  * `lineal`: **180 s**
  * `mlp`: **600 s**
  * `cnn`: **900 s** (calibrado para 50 épocas en `shared/reference_set.json`, donde la configuración pesada tarda ~`185 s`).

### 1.3 Diagnóstico de contención de hilos en contenedores Docker (*Thread Oversubscription*)
* **Hallazgo técnico:** En la primera medición distribuida en el host de 16 núcleos físicos, las librerías numéricas (`OpenBLAS` / `PyTorch`) detectaron los 16 CPUs del sistema anfitrión en lugar de los `2.0 CPUs` asignados por contenedor, generando saturación por cambio de contexto cuando corrían hasta 7 procesos hijos simultáneos por nodo (`T_seq = 682.7 s`, `T_par = 471.9 s`, *speedup* de `1.45x` con 4 reasignaciones).
* **Optimización aplicada:** Se fijó `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1` y `MKL_NUM_THREADS=1` por proceso trabajador en `docker-compose.yml`. Con este ajuste, la corrida oficial alcanzó **`34 DONE, 0 FAILED` en 1 solo intento** (`0` reasignaciones), reduciendo $T_{\text{seq}}$ a **`609.0 s`** y $T_{\text{par}}$ a **`217.3 s`** (**speedup de `2.80x`** y **70 % de eficiencia paralela** con 4 nodos, con pico de RAM de `1.02 GiB / 1.5 GiB` por nodo).

### 1.4 Control de calidad, revisión de PRs e integración en `main`
* Se auditó e integró cada entrega de Fase 3 en `main` verificando aislamiento de ramas, ausencia de archivos temporales (`state/`, `artifacts/`, `data/`) y ejecución limpia de la suite automatizada (**67 pruebas aprobadas** en `pytest` y escenarios de caos `CAOS OK`).

---

## 2. Resumen de entregables verificados en `main`
* **Conjunto de referencia congelado:** 34 trabajos (`8 lineal`, `18 mlp`, `8 cnn` a `50` épocas).
* **Benchmark oficial (`T1`):** `34 DONE, 0 FAILED`, $T_{\text{seq}} = 609.0\text{ s}$, $T_{\text{par}} = 217.3\text{ s}$, *Speedup* $= 2.80\times$.
* **Resiliencia y tolerancia a fallos (`T2–T9`):** Validada idempotencia, atomicidad sin archivos `.tmp-`, recuperación ante caída de nodo con reanudación de *checkpoints*, cancelación real de procesos hijos por *timeout* y persistencia tras reinicio del Coordinador.
