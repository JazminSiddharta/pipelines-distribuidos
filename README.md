# pipelines-distribuidos 

## Descripción

Sistema distribuido de entrenamiento de modelos lineales, MLP y CNN.
Un coordinador gRPC administra los trabajos y los nodos solicitan
tareas cuando tienen capacidad disponible. El dashboard muestra
el estado de los nodos y los trabajos.

## Requisitos

- Docker Desktop iniciado, utilizando contenedores Linux.
- Docker Compose disponible.
- Python 3.11.9 y las dependencias del proyecto para ejecutar el cliente local.
- Carpeta data/ procesada y compartida por Angeles.

Todos los comandos se ejecutan desde la raíz del repositorio.

## Preparar los datos

Descomprimir los archivos procesados directamente dentro de data/:

- objetos.csv
- recortes.npy
- recortes_meta.csv
- split.json

En Windows PowerShell, activar el entorno virtual existente:

```powershell
.\.venv\Scripts\Activate.ps1
```

Comprobar el entorno y los datos:

```powershell
python -m scripts.verify_setup
python -m data_prep.check_data
```

Los resultados esperados son TODO OK y DATOS OK.

El conjunto de prueba recibido tiene cero recortes de la clase
otros. Esta observación debe considerarse al interpretar las
métricas de clasificación.

## Configuración

Los nodos se conectan a coordinator:50051 dentro de Docker.
El cliente local utiliza localhost:50051.

El archivo docker-compose.yml permite configurar los recursos
mediante NODE_CPUS y NODE_MEM en el archivo local .env.

Los valores predeterminados actuales son 2 CPU y 3 GiB de memoria
por nodo. Estos límites se verificaron en la prueba de integración
local de Itzel. Los recursos para las mediciones oficiales deben
confirmarse para la computadora de Juan Pablo.

Para utilizar los pipelines reales, FAKE_MODE debe tener el valor 0.
Para las pruebas normales, SIMULATE_SLOW debe tener el valor 0.

Los nodos arrancan sin --stub y el dashboard utiliza --source grpc.

## Validar Docker Compose

```powershell
docker compose config --quiet
```

Si el comando termina sin errores, la configuración es válida.

## Levantar el sistema

Construir las imágenes y arrancar el coordinador, cuatro nodos
y el dashboard:

```powershell
docker compose up -d --build --wait --wait-timeout 120 coordinator node1 node2 node3 node4 dashboard
```

Consultar el estado:

```powershell
docker compose ps -a
```

Los seis servicios deben aparecer en estado healthy.

Abrir el dashboard en el navegador:

http://localhost:8080

Comprobar que los cuatro nodos aparecen UP.

## Enviar un entrenamiento lineal

Con el entorno virtual activo, ejecutar:

```powershell
python -m client.cli --addr localhost:50051 submit --file .\shared\examples\request_lineal_single.json
```

La respuesta incluye request_id y job_ids. Copiar el identificador
del trabajo y sustituir JOB_ID_DEVUELTO en estos comandos:

```powershell
python -m client.cli --addr localhost:50051 status --job-id JOB_ID_DEVUELTO
python -m client.cli --addr localhost:50051 result --job-id JOB_ID_DEVUELTO
```

El estado esperado al terminar es DONE. La consulta result devuelve
las métricas y la ruta del modelo.

## Almacenamiento

- ./data se monta en /data en modo de solo lectura.
- El volumen results almacena los modelos y las métricas.
- El volumen checkpoints almacena los avances del entrenamiento.
- El volumen coord_state conserva el estado del coordinador en /state.

Las rutas /results/... devueltas por el coordinador corresponden
al interior de los contenedores.

## Consultar registros y recursos

```powershell
docker compose logs --tail=50 coordinator node1 node2 node3 node4 dashboard
docker stats --no-stream
```

Los registros permiten revisar el registro de los nodos y los
errores de ejecución. Docker stats muestra el consumo y los
límites de memoria de los contenedores.

## Apagar el sistema

```powershell
docker compose down
```

Este comando detiene y elimina los contenedores y la red de Compose.
Los volúmenes nombrados conservan los resultados, checkpoints
y el estado del coordinador.

Agregar -v elimina también esos volúmenes y sus datos.

## Evidencia de integración F2

Se comprobó en la computadora de Itzel:

- Validación de datos con resultado DATOS OK.
- Arranque de los seis servicios en estado healthy.
- Registro de los cuatro nodos en el coordinador.
- Límites de 2 CPU y 3 GiB por nodo.
- Dashboard conectado por gRPC mostrando los cuatro nodos UP.
- Trabajo lineal job_987f457c98b41bce terminado en DONE por node1.
- Existencia de model.joblib y metrics.json en el volumen de resultados.

La prueba registrada corresponde al modelo lineal.
Las pruebas con MLP y CNN y las mediciones oficiales se
documentarán conforme se completen.