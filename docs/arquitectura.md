# Arquitectura del servidor distribuido de pipelines

## Objetivo

Distribuir trabajos de entrenamiento entre varios nodos para ejecutar
modelos de regresión lineal, MLP y CNN. Este documento describe el
diseño previsto del sistema.

## Componentes

- Cliente CLI. Envía solicitudes de entrenamiento y consulta sus resultados.
- Coordinador. Recibe solicitudes, organiza la cola de trabajos,
  registra los nodos y almacena el estado en SQLite.
- Nodos. Solicitan trabajos cuando tienen capacidad disponible,
  ejecutan los pipelines y reportan avances y resultados.
- Dashboard. Presenta el estado de los trabajos y de los nodos
  mediante una interfaz web.

## Diagrama de arquitectura

```mermaid
flowchart TD
    CLI["Cliente CLI"] <-->|Solicitudes y respuestas gRPC| C["Coordinador"]
    N["Nodos 1 a 4"] -->|PullJob, Heartbeat y reportes| C
    C -->|Trabajos y respuestas| N
    D["Dashboard web"] -->|GetSnapshot y StreamEvents| C
    C -->|Estado y eventos| D
    C <--> S["SQLite en /state"]
    A["Datos en /data"] -->|Lectura| N
    N --> R["Resultados y checkpoints"]
```

## Comunicación

El coordinador escucha las conexiones gRPC en el puerto 50051.
Los nodos se conectan como clientes y solicitan trabajo mediante PullJob.

Los nodos envían Heartbeat para informar que siguen activos.
También reportan el progreso y los resultados de sus trabajos.

El dashboard obtiene el estado inicial mediante GetSnapshot y recibe
actualizaciones mediante StreamEvents. Su interfaz web se presenta
en el puerto 8080.

## Almacenamiento

- /data. Datos de entrada montados en modo de solo lectura para los nodos.
- /results. Resultados y modelos generados, en un volumen compartido.
- /checkpoints. Avances del entrenamiento, en un volumen compartido.
- /state. Base de datos SQLite del coordinador, en un volumen persistente.

## Infraestructura Docker

Cada componente se ejecutará en su contenedor. Los nodos utilizarán
una imagen común.

Docker Compose configurará los servicios, sus variables de entorno,
los límites de CPU y memoria, los healthchecks y los volúmenes.

Se realizarán pruebas con 1, 2 y 4 nodos.

