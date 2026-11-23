# Bitácora F3 – Itzel

## 1. Responsabilidades
Infraestructura Docker Compose e integración del Dashboard.
Durante la Fase 3 participé en la revisión y validación de la infraestructura del sistema distribuido, especialmente en la configuración de Docker Compose y la integración del Dashboard.

## 2. Actividades realizadas
Se revisó el archivo docker-compose.yml, verificando la configuración de los siguientes servicios:
Coordinador del sistema.Cuatro nodos de procesamiento (node1, node2, node3, node4).
Dashboard de monitoreo.
Se comprobó la utilización de anclas YAML para reutilizar la configuración común de los nodos.

Revisión de optimizaciones
Se confirmó la integración de las siguientes variables de entorno:
OMP_NUM_THREADS: "1"
OPENBLAS_NUM_THREADS: "1"
MKL_NUM_THREADS: "1"
Estas variables permiten limitar los hilos utilizados por determinadas bibliotecas de cálculo numérico y reducir la competencia por recursos durante el procesamiento paralelo.

Validación de la configuración
Se ejecutó el comando: docker compose config --quiet
docker compose config --quiet

## 4. Conclusiones
La revisión permitió confirmar que la configuración de Docker Compose incorpora los servicios y las variables de optimización definidos para la Fase 3.
La validación de configuración se completó sin errores. Los resultados generales del equipo muestran una mejora del rendimiento del procesamiento paralelo respecto a la ejecución secuencial.