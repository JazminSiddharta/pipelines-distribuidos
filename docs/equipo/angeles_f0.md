# Bitácora — Fase 0

- Proyecto: Servidor distribuido de pipelines de entrenamiento
- Integrante: Angeles Cano
- Fecha: 17 de noviembre de 2026
- Rama: angeles

## Objetivo
Preparar el entorno de desarrollo, completar la prueba de humo Git
y validar la carga de nuScenes v1.0-mini.

## Actividades realizadas
1. Se clonó el repositorio en C:\Proyectos\pipelines-distribuidos.
2. Se creó y publicó la rama personal angeles.
3. Se creó el entorno virtual .venv con Python 3.11.9.
4. Se instalaron las dependencias base y PyTorch para CPU.
5. Se ejecutó python -m scripts.verify_setup con resultado TODO OK.
6. Se creó docs/equipo/angeles.txt y se abrió el PR #8.
   El equipo realizó el merge y se actualizó la rama angeles.
7. Se instaló nuscenes-devkit 1.2.0 y se comprobó su importación.
8. Se descargó v1.0-mini.tgz desde nuScenes y se extrajo en nuscenes/.
9. Se cargó el dataset con NuScenes y se validaron:
   - 10 escenas.
   - 404 muestras.
   - 18538 anotaciones.
10. Se confirmó que nuscenes/ está ignorado por Git.
11. Se consultaron los recursos de Docker:
    - CPUs: 8.
    - Memoria total: 7.586 GiB.

## Incidencias y soluciones
- nuscenes-devkit 1.1.11 falló durante la instalación de Matplotlib.
  Se utilizó nuscenes-devkit 1.2.0 y las verificaciones posteriores
  fueron satisfactorias.
- requirements-dataprep.txt conserva la versión 1.1.11.
  Queda pendiente coordinar su actualización con el equipo.
- La carpeta de Drive del profesor aparecía vacía.
  Por indicación del equipo se descargó el dataset del sitio oficial.
- Docker Engine no estaba iniciado.
  Se abrió Docker Desktop y después docker info funcionó.

## Evidencias
- Captura de verify_setup: TODO OK.
- PR #8: https://github.com/JazminSiddharta/pipelines-distribuidos/pull/8
- Captura: VALIDACION OK: 10 escenas cargadas.
- Salida de docker info.
- Captura de git check-ignore y estado limpio antes de esta bitácora.

## Resultado
Actividades personales de F0 realizadas y carga de las 10 escenas validada.
