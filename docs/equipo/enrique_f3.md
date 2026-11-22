# Bitácora — Fase 3: los 3 modelos, fallos e idempotencia

- Integrante: Luis Enrique Montes Hernández (Enrique, agente de nodo y tolerancia a fallos)
- Fecha: 20 al 22 de noviembre de 2026
- Rama: enrique
- PRs: F3 del nodo + `tests/chaos.py` (mergeado), cancelación real con procesos (mergeado)
  y T7 + escenario `breaker` + evidencia en UTF-8 en `tests/chaos.py`

## Actividades

### 1. Log de reanudación desde checkpoint (T7)
**Qué se hizo:** `node/runner.py` detecta `checkpoints/<job_id>/ckpt.pt` y registra
`job_X: resumiendo desde epoca N de M (intento K, nodo X)` con la primera época que reporta el pipeline.

**Por qué:** cuando un nodo cae, el trabajo se reasigna y el nuevo nodo debe continuar donde se quedó
el anterior, no empezar de cero. El log lo demuestra en la demo y en la prueba T7.

### 2. Resultado tardío de un nodo lento (T5)
**Qué se hizo:** si el coordinador reasigna un trabajo cuando su entrenamiento ya terminó (nodo lento con
`SIMULATE_SLOW` o cancelación en la última época), el nodo publica y reporta el resultado de todos modos.
El coordinador lo descarta como obsoleto (`duplicates_discarded`).

**Por qué:** T5 pide demostrar que un resultado tardío no se duplica ni sustituye al bueno. Antes el nodo
abortaba y el contador se quedaba en 0.

### 3. Limpieza de temporales huérfanas (T3)
**Qué se hizo:** al publicar un resultado, el nodo borra las carpetas `results/<job_id>.tmp-*` de ese mismo
trabajo pero solo de intentos anteriores (un nodo muerto con `docker kill` no alcanza a borrar la suya).

**Por qué:** T3 exige un resultado por `job_id` y cero `.tmp-`. La primera versión borraba también las
de intentos posteriores y un nodo tardío le borró la carpeta al nodo que seguía entrenando; la suite de
caos lo detectó (circuit breaker del relevo en `DEGRADED`) y se corrigió limitando a intentos anteriores.

### 4. Suite de caos en Docker (`tests/chaos.py`, reciclada de Invernodo)
**Qué se hizo:** cuatro escenarios que arrancan limpio (`docker compose down -v`), provocan la falla real
y revisan con PASA/FALLA:

| Escenario | Falla provocada | Pruebas |
|---|---|---|
| `nodo` | `docker kill node2` con un trabajo en curso | T4 + T3 |
| `coordinador` | `docker compose restart coordinator` a la mitad | T6 + T3 |
| `lento` | nodo con `SIMULATE_SLOW=200`, reasignación por timeout | T5 + T3 |
| `repetido` | reenviar la misma petición | T2 + T3 |

**Por qué:** deja las pruebas de resiliencia repetibles con un solo comando, para correrlas igual en la
compu de medición. Al construirla aparecieron dos problemas que no eran del nodo:
- `docker compose up node1` a mitad de prueba recreaba el coordinador (dependencia) y el trabajo regresaba
  a PENDING por recuperación, no por timeout. Se cambió a `docker compose run --no-deps`.
- El coordinador ignoraba `TIMEOUT_SCALE`; se le avisó a Jazmín, lo implementó y se revisó su PR.

### 5. Cancelación real: un proceso por trabajo y (job_id, intento)
**Qué se hizo:** con datos reales, Ángeles vio que un Lasso (78–109 s) o un MLP cancelado seguía usando CPU
y alentaba los siguientes trabajos del nodo, y que dos intentos del mismo trabajo en el mismo nodo se
pisaban. Ahora cada entrenamiento corre en un proceso hijo (`multiprocessing`, modo spawn) que se mata con
`terminate/kill` al cancelar, aunque vaya a la mitad de una época. El agente identifica los trabajos por
`(job_id, intento)` y, si llega un intento nuevo, mata el viejo.

**Por qué:** con hilos no se puede detener un entrenamiento ya empezado. Sin esto, los timeouts en cascada
dejaban trabajos en FAILED y T1 no llegaba a 34 DONE.

### 6. Revisión de PRs de Jazmín
- `TIMEOUT_SCALE` en el coordinador (PullJob y watchdog): probado y mergeado.
- PR #25 `JOB_TIMEOUT_S` (lineal 180 s, mlp 600 s, cnn 900 s): probado y mergeado.

### 7. Hilos de OpenBLAS/OpenMP y mediciones oficiales
**Qué se hizo:** en la primera medición oficial (compu de Juan Pablo) los Lasso pasaban del timeout de 180 s
aunque solos tardan 1.3 s. Se identificó que, dentro de Docker, numpy/scikit-learn ven las 16 CPUs de la
máquina (`NODE_CPUS=2.0` limita el uso, no lo que ven) y cada proceso abría unos 16 hilos peleando por 2
CPUs; `torch` ya estaba en 1 hilo. Se propuso fijar `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS` y
`MKL_NUM_THREADS` en 1 dentro de `&node-env` del `docker-compose.yml` (no en el código del nodo), para que
aplique igual al baseline (corre dentro de `node1`) y al T1, y se repitieron ambas mediciones.

**Por qué:** sin el ajuste el speedup salía castigado por un error de configuración y no por el diseño.

| Medición | 16 hilos (antes) | 1 hilo (oficial) |
|---|---|---|
| Baseline secuencial T_seq (34 trabajos, 1 nodo) | 682.7 s | 609.0 s |
| T1 distribuido T_par (34 trabajos, 4 nodos) | 471.9 s | 217.3 s |
| Speedup | 1.45x | 2.80x (70 % de eficiencia) |
| Reasignaciones por timeout en T1 | 4 | 0 (34 DONE, 0 FAILED, todos en 1 intento) |
| RAM máxima por nodo | — | 1.02 GiB de 1.5 GiB |

El grid lineal pasó de 79.5 s a 1.3 s en total: el Lasso con alpha 0.01 tardaba 74.7 s solo por la
saturación de hilos.

### 8. Revisión de las pruebas oficiales de resiliencia y cierre de T7 y T9
**Qué se hizo:** se revisaron las salidas y logs de `docs/equipo/caos/`: los cuatro escenarios dan CAOS OK
y los logs del coordinador lo respaldan (`NODE_DOWN` + `JOB_REASSIGNED` en T4, 4 reasignaciones por timeout
en T5 con `TIMEOUT_SCALE=0.1`, "Recuperados 8 trabajos RUNNING -> PENDING tras reinicio" en T6). Se
señalaron tres detalles: el resumen marcaba T4 con la corrida fallida de `request_cnn_single`, los archivos
quedaron en UTF-16 y faltaba la evidencia de T7 (la línea "resumiendo desde epoca N" la escribe el nodo,
no el coordinador). Para cerrarlos se agregó a `tests/chaos.py`:
- T7 automático en `nodo`: si el trabajo de node2 es MLP o CNN, espera 2 épocas antes del `docker kill`
  (para que haya checkpoint) y busca "resumiendo desde epoca" en el log de `node1`.
- Escenario `breaker` (T9): un nodo con `DATA_DIR` inexistente falla 3 trabajos seguidos, su circuit
  breaker se abre (DEGRADED) y el nodo sano termina esos trabajos.
- `--evidencia CARPETA`: guarda el resultado PASA/FALLA y los logs del coordinador y de los nodos en UTF-8.

**Por qué:** T7 y el estado DEGRADED eran lo único de la Fase 3 sin evidencia.

## Validación
- `python -m pytest shared/tests node/tests coordinator/tests tests -q` → 67 passed.
- Prueba unitaria con proceso real: un pipeline atorado 60 s dentro de una época se cancela y muere en
  menos de 15 s, sin procesos hijos vivos ni carpetas `.tmp-`.
- Suite de caos (lineales, 2 nodos en Docker, con el nodo de procesos):

| Escenario | Tiempo | Resultado |
|---|---|---|
| `nodo` | 52 s | 8 DONE, 0 FAILED, 4 reasignados, node2 DOWN, intento ≥ 2, cero `.tmp-` → CAOS OK |
| `coordinador` | 39 s | 8 DONE, sin pérdida de DONE, nodos UP, 0 descartados → CAOS OK |
| `lento` | 118 s | 8 DONE, 4 reasignados por timeout, relevo con intento ≥ 2, 4 tardíos descartados → CAOS OK |
| `repetido` | 27 s | mismos `job_id`, `already_existing` correcto, DONE no crece → CAOS OK |
| `breaker` (T9) | 65 s | `chaos-roto` pasó a DEGRADED (breaker OPEN), sus trabajos los terminó el nodo sano, 8 DONE, 0 FAILED → CAOS OK |

## Pruebas oficiales de resiliencia (compu de medición, datos reales)

| Prueba | Resultado |
|---|---|
| T2 + T3 `repetido` | CAOS OK: mismos `job_id`, `already_existing` correcto, 8 carpetas, cero `.tmp-` |
| T4 + T3 `nodo` (8 CNN) | CAOS OK: node2 DOWN, 1 reasignado, el CNN terminó DONE en el intento 2 |
| T5 `lento` (`TIMEOUT_SCALE=0.1`) | CAOS OK: 4 reasignados por timeout, el relevo los terminó, 4 tardíos descartados |
| T6 + T3 `coordinador` | CAOS OK: reinicio a la mitad, ningún DONE perdido, nodos re-registrados |

## Interpretación y alcance
Las pruebas de la tabla de validación se hicieron en la laptop de Enrique con datos sintéticos
(`make_fake_data`) y trabajos lineales: demuestran el comportamiento ante fallas, no tiempos. Los tiempos
y las pruebas oficiales son los de la compu de medición con datos reales (sección 7 y la tabla anterior).

## Pendientes
- Correr en la compu de medición, con datos reales, los dos escenarios nuevos:
  `python -m tests.chaos nodo --file shared/examples/request_reference_cnn.json --evidencia docs/equipo/caos`
  (T4 + T7) y `python -m tests.chaos breaker --no-build --evidencia docs/equipo/caos` (T9).

## Evidencia
- Capturas de pytest y de los cuatro escenarios de caos en la laptop de Enrique.
- Oficiales: `docs/equipo/baseline_oficial/`, `docs/equipo/t1/`, `docs/equipo/caos/` (y las versiones
  con 16 hilos en `baseline_v1_16hilos/` y `t1_v1_16hilos/`).
