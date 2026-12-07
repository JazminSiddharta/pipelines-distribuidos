# pipelines-distribuidos

# Equipo de Desarrollo:

- Jazmin Siddharta Pérez Montero — Líder Técnica, Coordinador gRPC, Persistencia SQLite WAL y Control de Calidad.
- Luis Enrique Montes Hernández — Agente Trabajador (node/), Ejecución Aislada por Procesos (multiprocessing) y Suite de Resiliencia.
- Itzel Ramírez Medina — Infraestructura Docker Compose, Cuotas de Recursos y Monitoreo de Contenedores
- María de los Ángeles Ocelo Cano — Ingeniería de Datos (nuScenes), Baseline Secuencial y Verificación de Equivalencia (compare_metrics).
- Abigail Caballero Trejo — Pipelines de Modelos (MLP y CNN), Calibración de Épocas e Interpretación de Métricas.
- Juan Pablo Villagran Quiroz — Ejecución de Benchmarks Oficiales, Experimentos Controlados (EXP-01..03) y Evidencias de Caos.


## Descripción

Sistema distribuido de entrenamiento de modelos lineales, MLP y CNN sobre **nuScenes v1.0-mini**. Un coordinador gRPC administra los trabajos con persistencia en SQLite (modo WAL) y los nodos trabajadores solicitan tareas cuando tienen capacidad disponible según su política *Bulkhead*. El dashboard web muestra en tiempo real el estado de los nodos, el *Circuit Breaker*, el avance de los trabajos, una alerta destacada cuando cae un worker, gráficas en vivo de carga por nodo y de pérdida por época, y una bitácora de eventos con filtros.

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

## Despliegue en varias computadoras (coordinador + workers)

Además del clúster en una sola máquina con Docker Compose, el sistema funciona con **una laptop como coordinador** y **las demás como workers**. No hay que cambiar código: los nodos siempre inician la conexión (modelo *pull* por gRPC), así que solo necesitan la IP del coordinador.

**Cómo se comunican:** gRPC sobre HTTP/2 y TCP en el puerto `50051`, con el contrato de `shared/pipelines.proto` serializado con Protocol Buffers. Cada worker llama a `RegisterNode`, envía `Heartbeat` cada 2 s, pide trabajo con `PullJob` según su capacidad libre y reporta con `ReportProgress` y `ReportResult`. El coordinador escucha en todas las interfaces (`[::]:50051`).

**Requisitos:**
- Todas las laptops en la **misma red**. Recomendado: el *hotspot* de un celular, porque las redes de la escuela suelen bloquear la conexión entre equipos.
- En cada worker: el repositorio actualizado, el entorno virtual con `requirements.txt` y la carpeta `data/` completa.

### En la laptop coordinador

1. Obtener la IP en la red compartida (Dirección IPv4 del adaptador Wi-Fi):

        ipconfig

2. Abrir el puerto en el firewall (PowerShell **como administrador**, una sola vez):

        New-NetFirewallRule -DisplayName "gRPC 50051" -Direction Inbound -Protocol TCP -LocalPort 50051 -Action Allow

3. Detener Docker si estaba corriendo (`docker compose down`) para liberar el puerto. Para empezar con estado limpio, renombrar `state\coordinator.db` si existe.
4. Levantar el coordinador fuera de Docker (si Windows pregunta, permitir a Python en redes privadas y públicas):

        .\.venv\Scripts\Activate.ps1
        python -m coordinator.main

5. En otra terminal, el dashboard:

        python -m dashboard.app --source grpc --addr localhost:50051

   Queda disponible en `http://localhost:8080`.

### En cada laptop worker

1. Comprobar que se alcanza al coordinador (sustituir `IP_COORDINADOR`); debe responder `TcpTestSucceeded : True`:

        Test-NetConnection IP_COORDINADOR -Port 50051

2. Si el nodo ya se había corrido antes en esa laptop, renombrar las carpetas `results` y `checkpoints`.
3. Configurar y arrancar el nodo. Cada worker usa un `NODE_ID` **distinto** (`node1`, `node2`, ...):

        .\.venv\Scripts\Activate.ps1
        $env:COORDINATOR_ADDR="IP_COORDINADOR:50051"
        $env:NODE_ID="node1"
        $env:OMP_NUM_THREADS="1"
        $env:OPENBLAS_NUM_THREADS="1"
        $env:MKL_NUM_THREADS="1"
        python -m node.main

   El nodo aparece como `UP` en el dashboard del coordinador.

### Prueba de la demostración (desde la laptop coordinador)

    python -m client.cli submit --file shared/examples/request_lineal_grid.json
    python -m client.cli submit --file shared/examples/request_reference_mlp.json

Con trabajos MLP corriendo, cerrar de golpe la terminal de un worker. En unos 6 s el dashboard muestra la alerta **"Worker caído"** con los trabajos que tenía, en qué época iban y a qué nodo se reasignaron. Al final:

    python -m client.cli summary

**Diferencia con el despliegue en Docker:** cada laptop guarda `results/` y `checkpoints/` en su propio disco. Si un worker cae, el trabajo se reasigna y vuelve a empezar desde la época 0 en otra laptop (la reanudación desde *checkpoint* de T7 requiere almacenamiento compartido, como los volúmenes de Docker). La idempotencia, los *heartbeats*, la reasignación y el *circuit breaker* funcionan igual porque dependen del coordinador.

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
