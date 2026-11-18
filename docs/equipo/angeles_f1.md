# Bitácora — Fase 1: preparación de datos

- Integrante: Angeles Cano
- Fecha: 18 de noviembre de 2026
- Rama: angeles
- Dataset: nuScenes v1.0-mini
- Versión de datos: nuscenes-mini-v1.0-split-v1

## Actividades
1. Se validó la partición fija: 6 escenas train, 2 val y 2 test,
   sin traslapes y coincidentes con las 10 escenas del dataset.
2. Se implementó data_prep/build_tables.py:
   dimensiones, distancia XY a LIDAR_TOP, visibilidad,
   puntos LiDAR/Radar y norma de velocidad.
3. Se comprobó la carga con pipelines.common.load_tabular
   para num_lidar_pts y speed, con 8 características por objeto.
4. Se implementó data_prep/build_crops.py:
   proyección en CAM_FRONT, descarte de cajas menores de 8 px
   y recortes RGB de 64x64 almacenados como uint8.
5. Se implementó data_prep/check_data.py:
   integridad de tablas, etiquetas, índices, formas y particiones.
6. Se preparó datos_pipelines_angeles_f1.zip para compartir.

## Resultados
- Objetos: 18538.
- Recortes: 5357, forma (5357, 64, 64, 3), tipo uint8.
- Recortes train: 3796.
- Recortes val: 939.
- Recortes test: 622.
- Velocidades no disponibles: 30.
- Resultado del validador: DATOS OK.

## Observaciones
- Las velocidades no estimables permanecen vacías.
  load_tabular las descarta cuando el objetivo es speed.
- Test no contiene recortes de la clase otros.
  Se mantuvo la partición acordada; esta limitación debe
  considerarse al interpretar las métricas de clasificación.
- cnn.py sigue siendo una simulación. La integración con
  la CNN real queda pendiente.
- Entorno utilizado: nuscenes-devkit 1.2.0.
  requirements-dataprep.txt conserva 1.1.11; queda pendiente
  coordinar la actualización con el equipo.

## Reproducción desde la raíz, con .venv activo
Se requiere nuScenes v1.0-mini extraído en nuscenes/.

    New-Item -ItemType Directory -Force .\data
    Copy-Item .\data_prep\split.json .\data\split.json
    python -m data_prep.build_tables
    python -m data_prep.build_crops
    python -m data_prep.check_data

Los comandos de generación reemplazan los archivos de salida.

## Archivos generados
- data/objetos.csv
- data/split.json
- data/recortes.npy
- data/recortes_meta.csv

## Evidencias
- docs/equipo/angeles_f1_validacion.txt
- Capturas de carga tabular para num_lidar_pts y speed.
- Captura de generación de recortes.
- Captura de DATOS OK.

## Estado de entrega
Implementación y validación local realizadas.
Pendiente: revisión del PR y compartir el ZIP con el equipo.
