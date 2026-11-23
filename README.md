# pipelines-distribuidos

## Descripción

Sistema distribuido de entrenamiento de modelos lineales, MLP y CNN sobre **nuScenes v1.0-mini**. Un coordinador gRPC administra los trabajos con persistencia en SQLite (modo WAL) y los nodos trabajadores solicitan tareas cuando tienen capacidad disponible según su política *Bulkhead*. El dashboard web muestra en tiempo real el estado de los nodos, el *Circuit Breaker* y el avance de los trabajos.

## Requisitos

- Docker Desktop iniciado, utilizando contenedores Linux.
- Docker Compose disponible.
- Python 3.11.9 y las dependencias del proyecto para ejecutar el cliente local (`requirements.txt`).
- Carpeta `data/` procesada (`objetos.csv`, `recortes.npy`, `recortes_meta.csv`, `split.json`).

Todos los comandos se ejecutan desde la raíz del repositorio.

## Preparar los datos

Colocar los archivos procesados directamente dentro de `data/`:

- `objetos.csv`
- `recortes.npy`
- `recortes_meta.csv`
- `split.json`

En Windows PowerShell, activar el entorno virtual y comprobar entorno y datos:

    .\.venv\Scripts\Activate.ps1
    python -m scripts.verify_setup
    python -m data_prep.check_data

Los resultados esperados son `TODO OK` y `DATOS OK`. *(Nota: el conjunto de prueba de `split v1` tiene cero recortes de la clase `otros`, consideración documentada en `docs/interpretacion_modelos.md`).*

## Configuración

Los nodos se conectan a `coordinator:50051` dentro de Docker; el cliente local utiliza `localhost:50051`.

El archivo `docker-compose.yml` establece por defecto las cuotas oficiales validadas en Fase 3:
- `NODE_CPUS=2.0` y `NODE_MEM=1536m` (1.5 GiB) por nodo trabajador.
- `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1` y `MKL_NUM_THREADS=1` para evitar saturación de hilos en contenedores.
- `FAKE_MODE=0` y `SIMULATE_SLOW=0` para ejecución con pipelines reales.
- Tiempos límite por familia (`JOB_TIMEOUT_S`): `lineal=180s`, `mlp=600s`, `cnn=900s` (escalables con `TIMEOUT_SCALE`).

## Validar y levantar el sistema

    docker compose config --quiet
    docker compose up -d --build --wait --wait-timeout 120 coordinator node1 node2 node3 node4 dashboard
    docker compose ps -a

Los seis servicios deben aparecer en estado `healthy`. El Dashboard queda disponible en `http://localhost:8080`.

## Enviar trabajos y consultar resultados

Con el entorno virtual activo:

    python -m client.cli --addr localhost:50051 submit --file .\shared\examples\request_lineal_single.json
    python -m client.cli --addr localhost:50051 status --job-id JOB_ID_DEVUELTO
    python -m client.cli --addr localhost:50051 result --job-id JOB_ID_DEVUELTO

## Almacenamiento

- `./data` se monta en `/data` en modo de solo lectura.
- Volumen `results`: modelos y métricas (`model.joblib` / `model.pt` y `metrics.json`) escritos atómicamente.
- Volumen `checkpoints`: puntos de control por época para reanudación ante fallos.
- Volumen `coord_state`: base de datos SQLite del coordinador en `/state`.

## Pruebas automatizadas y resiliencia

    python -m pytest shared/tests node/tests coordinator/tests tests -q
    python -m tests.chaos nodo --no-build
    python -m tests.chaos coordinador --no-build
    python -m tests.chaos lento --no-build
    python -m tests.chaos repetido --no-build
    python -m tests.chaos breaker --no-build

## Apagar el sistema

    docker compose down

Agregar `-v` elimina también los volúmenes nombrados (`results`, `checkpoints`, `coord_state`).

## Resultados Oficiales (Cierre Fase 3)

Mediciones ejecutadas sobre los **34 trabajos de referencia** (`8` lineales, `18` MLP y `8` CNN a `50` épocas):
- **Baseline secuencial (1 nodo):** $T_{\text{seq}} = 609.0446\text{ s}$ (`34/34 DONE`).
- **Clúster distribuido (4 nodos):** $T_{\text{par}} = 217.2980\text{ s}$ (`34 DONE, 0 FAILED, 0 reasignaciones`).
- **Aceleración (*Speedup*):** **$2.80\times$** (eficiencia paralela del **$70.07\,\%$**, reducción de tiempo del **$64.32\,\%$**, RAM pico de `1.02 GiB / 1.50 GiB` por nodo).
- **Equivalencia numérica (`compare_metrics`):** `PASS` (`34/34` trabajos con cero diferencias frente al *baseline*).
- **Documentación completa:** Ver `docs/reporte_final.md`, `docs/bitacora.md`, `docs/interpretacion_modelos.md` y bitácoras individuales en `docs/equipo/`.
