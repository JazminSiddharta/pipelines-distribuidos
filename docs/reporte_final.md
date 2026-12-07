# Reporte Final: Servidor Distribuido de Entrenamiento de Pipelines de Aprendizaje Automático

**Proyecto Final — Sistemas Distribuidos**  
**Fecha:** 23 de noviembre de 2026  
**Equipo de Desarrollo:**
* **Jazmin Siddharta Pérez Montero** — Líder Técnica, Coordinador gRPC, Persistencia SQLite WAL y Control de Calidad
* **Luis Enrique Montes Hernández** — Agente Trabajador (`node/`), Ejecución Aislada por Procesos (`multiprocessing`) y Suite de Resiliencia
* **Itzel Ramírez Medina** — Infraestructura Docker Compose, Cuotas de Recursos y Monitoreo de Contenedores
* **María de los Ángeles Ocelo Cano** — Ingeniería de Datos (`nuScenes`), *Baseline* Secuencial y Verificación de Equivalencia (`compare_metrics`)
* **Abigail Caballero Trejo** — Pipelines de Modelos (`MLP` y `CNN`), Calibración de Épocas e Interpretación de Métricas
* **Juan Pablo Villagran Quiroz** — Ejecución de *Benchmarks* Oficiales, Experimentos Controlados (`EXP-01..03`) y Evidencias de Caos

---

## 1. Resumen Ejecutivo

Se diseñó, implementó y validó un **sistema distribuido tolerante a fallos** bajo arquitectura **Maestro–Trabajador** para ejecutar entrenamientos de aprendizaje automático sobre datos reales de conducción autónoma (**nuScenes v1.0-mini**). El sistema orquesta tres familias de modelos (**Regresión Lineal**, **Perceptrón Multicapa [MLP]** y **Red Neuronal Convolucional [CNN]**) sobre un clúster contenerizado de 4 nodos trabajadores gestionados mediante **gRPC**, almacenamiento persistente en **SQLite (modo WAL)** y un **Dashboard web en tiempo real**.

En el *benchmark* oficial de **34 trabajos de referencia** (`8` lineales, `18` MLP y `8` CNN a `50` épocas) ejecutado bajo cuotas estrictas de hardware (`2.0 CPUs` y `1536 MiB` de RAM por nodo), el sistema redujo el tiempo total de ejecución de **$609.0446\text{ s}$** (secuencial en 1 nodo) a **$217.2980\text{ s}$** (distribuido en 4 nodos), alcanzando un ***speedup* oficial de $2.80\times$**, una **eficiencia paralela del $70.07\,\%$** y una **reducción de tiempo del $64.32\,\%$**, con **$34/34$ trabajos completados en un solo intento (`0 FAILED`)** y equivalencia numérica exacta (`0` diferencias) frente a la ejecución secuencial.

---

## 2. Arquitectura del Sistema Distribuido

### 2.1 Componentes y Topología
El sistema se despliega mediante Docker Compose en 6 servicios aislados:
1. **Coordinador (`coordinator`, puerto `50051`):** Servidor gRPC con estado persistido en SQLite (`WAL` y `busy_timeout`). Administra la cola de trabajos, implementa idempotencia por *hashes* deterministas `SHA-256`, asigna tareas respetando capacidad por familia (*Bulkhead*), supervisa *heartbeats* y reasigna trabajos ante fallos o expiración de tiempos límite (*watchdog*).
2. **Nodos Trabajadores (`node1` a `node4`):** Agentes autónomos que solicitan trabajo bajo demanda (`PullJob`), ejecutan cada entrenamiento en un proceso hijo independiente (`multiprocessing` con método `spawn`), guardan puntos de control (*checkpoints*) al cierre de cada época en redes neuronales y reportan progreso mediante `Heartbeat` y `ReportResult`.
3. **Dashboard Web (`dashboard`, puerto `8080`):** Interfaz de observabilidad conectada por gRPC (`GetSnapshot` y `StreamEvents`) y servida al navegador mediante *Server-Sent Events*. Visualiza en tiempo real el estado de los nodos (`UP`, `DEGRADED`, `DOWN`) y del *Circuit Breaker* (`CLOSED`, `OPEN`); muestra una **alerta destacada cuando cae un worker** (nodo, trabajos que tenía, época en la que iban y nodo al que se reasignaron) o cuando se abre su *breaker*; incluye **gráficas en vivo** de trabajos activos por nodo y de pérdida por época de los trabajos MLP y CNN, **barra de progreso** por trabajo y por nodo, y una **bitácora de eventos con filtros** por tipo, nodo y `job_id`.
4. **Cliente CLI (`client.cli`):** Herramienta de línea de comandos para enviar lotes JSON (`submit`), consultar avance (`status`) y recuperar métricas o rutas de artefactos (`result`).

### 2.2 Flujo de Comunicación y Almacenamiento
* **Volúmenes compartidos:** `/data` (montado en solo lectura con el conjunto procesado), `/results` (modelos entrenados y métricas escritas atómicamente), `/checkpoints` (estados intermedios por época) y `/state` (base de datos SQLite del Coordinador).
* **Control de admisión (*Bulkhead*) y tiempos límite (`JOB_TIMEOUT_S`):** Para evitar desbordamientos de memoria (`OOMKilled`) por concurrencia excesiva dentro de cada contenedor de `1536 MiB`, cada nodo admite simultáneamente hasta `4` trabajos lineales, `2` MLP y `1` CNN, con tiempos límite calibrados bajo carga en `180 s` (`lineal`), `600 s` (`mlp`) y `900 s` (`cnn`), escalables dinámicamente mediante `TIMEOUT_SCALE`.

### 2.3 Despliegue en Varias Computadoras
Además del clúster contenerizado en un solo equipo (usado para las mediciones oficiales, con nodos idénticos de `2.0 CPUs` y `1536 MiB` para que la comparación $T_{\text{seq}}$ contra $T_{\text{par}}$ fuera justa), el sistema se ejecutó con **una laptop como Coordinador y las laptops del equipo como trabajadores**, sin cambios de código:
* **Red:** todas las laptops en la misma red (*hotspot* de celular, porque la red escolar aísla los equipos entre sí). El Coordinador escucha en todas las interfaces (`[::]:50051`) y se abrió el puerto TCP `50051` en el firewall de Windows.
* **Comunicación:** gRPC sobre HTTP/2/TCP con el contrato `shared/pipelines.proto` (Protocol Buffers). Como el modelo es *pull*, cada trabajador solo necesita la dirección del Coordinador (`COORDINATOR_ADDR=IP:50051`) y un `NODE_ID` único; el Coordinador no necesita conocer a los trabajadores de antemano.
* **Resultado:** los trabajadores remotos se registraron (`NODE_REGISTERED`) y aparecieron como `UP` en el Dashboard del Coordinador.
* **Diferencia con Docker:** cada laptop guarda `results/` y `checkpoints/` en su propio disco, por lo que un trabajo reasignado tras la caída de un trabajador reinicia desde la época `0`; la reanudación desde *checkpoint* (T7) requiere almacenamiento compartido. La idempotencia, los *heartbeats*, la reasignación y el *Circuit Breaker* funcionan igual porque residen en el Coordinador.
* **Paso a paso:** sección *"Despliegue en varias computadoras"* del `README.md`.

---

## 3. Conjunto de Datos y Metodología Experimental

* **Fuente y partición:** Se utilizó **nuScenes v1.0-mini** (10 escenas totales), aplicando una **partición estricta por escena** (`nuscenes-mini-v1.0-split-v1`, semilla `42`: 6 escenas para entrenamiento, 2 para validación y 2 para prueba) para evitar fuga de información (*data leakage*) entre fotogramas consecutivos de una misma secuencia.
* **Tareas de aprendizaje:**
  * **Regresión tabular (`lineal` y `mlp`):** Predicción de la densidad de puntos LiDAR (`num_lidar_pts`) a partir de 8 variables geométricas, de distancia, visibilidad y categoría codificada (*one-hot*).
  * **Clasificación visual (`cnn`):** Clasificación de recortes de imagen (`32×32 px` y `64×64 px`) en 3 categorías (`vehiculo`, `peaton`, `otros`).
* **Determinismo:** Cada configuración recibe un identificador determinista `job_id` derivado del *hash* `SHA-256` de su definición y semilla (`42`), garantizando reproducibilidad bit a bit.

---

## 4. Evaluación de Rendimiento y Aceleración (*Speedup*)

Las mediciones oficiales se realizaron en el entorno de referencia (host de 16 núcleos físicos, Docker con 4 nodos limitados a `NODE_CPUS=2.0` y `NODE_MEM=1536m`).

### 4.1 Comparativa Oficial (`REF` — 34 Trabajos)

| Escenario de Ejecución | Configuración de Hilos | Resultado (`DONE / FAILED`) | Reasignaciones | Tiempo Total | *Speedup* ($S$) | Eficiencia ($E$) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Secuencial (1 nodo — v1)** | Sin límite de hilos | `34 / 0` | 0 | $682.7000\text{ s}$ | — | — |
| **Distribuido (4 nodos — v1)** | Sin límite de hilos | `34 / 0` | 4 | $471.9000\text{ s}$ | $1.45\times$ | $36.25\,\%$ |
| **Secuencial Oficial (1 nodo)** | `OMP/OPENBLAS/MKL=1` | `34 / 0` | 0 | **$609.0446\text{ s}$** | — | — |
| **Distribuido Oficial (4 nodos)** | `OMP/OPENBLAS/MKL=1` | **`34 / 0`** | **0** | **$217.2980\text{ s}$** | **$2.80\times$** | **$70.07\,\%$** |

### 4.2 Hallazgos Técnicos Clave
1. **Contención de hilos en contenedores (*Thread Oversubscription*):** En la primera corrida distribuida (`v1`), las librerías numéricas (`OpenBLAS` y `PyTorch`) detectaron los 16 núcleos físicos del anfitrión en lugar de las `2.0 CPUs` asignadas a cada contenedor. Al coexistir hasta 7 procesos hijos por nodo (`4 lineales + 2 MLP + 1 CNN`), la contención por cambio de contexto elevó el tiempo de modelos `Lasso` de $1.3\text{ s}$ a más de $180\text{ s}$, provocando 4 reasignaciones por *timeout* ($1.45\times$). Al fijar `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1` y `MKL_NUM_THREADS=1`, se eliminó la saturación y el *speedup* subió a **$2.80\times$** sin una sola reasignación.
2. **Ruta crítica impuesta por *Bulkhead*:** El *speedup* se estabiliza en $2.80\times$ (eficiencia del $70.07\,\%$) respecto al ideal teórico de $4.00\times$ porque la política `BULKHEAD["cnn"] = 1` serializa las redes convolucionales pesadas (`64×64 px`, `50` épocas, $\sim 185\text{ s}$ en carga), que dominan el tiempo de pared del lote.
3. **Uso de memoria bajo carga máxima:** El consumo pico registrado con `docker stats` fue de **$1.02\text{ GiB}$ por contenedor** frente al límite de $1.50\text{ GiB}$ (`1536m`), operando con margen seguro y cero eventos *OOMKilled*.
4. **Equivalencia numérica (`compare_metrics`):** La comparación automatizada de los 34 trabajos entre la ejecución secuencial oficial y la ejecución distribuida arrojó **`PASS` con `34/34` trabajos coincidentes y `0` diferencias** (tolerancia absoluta y relativa cero en todas las métricas y matrices de confusión).

---

## 5. Resultados Predictivos y Experimentos Controlados

### 5.1 Mejores Configuraciones por Familia (`REF`)

| Familia de Modelo | `job_id` Óptimo | Configuración Seleccionada | Validación | Prueba (*Test*) |
| :--- | :--- | :--- | :--- | :--- |
| **Regresión Lineal** | `job_ccfe62457359a3ac` | `lasso`, `alpha=10`, `scaler=true` | $\text{RMSE} = 131.18$, $R^2 = -0.331$ | $\text{RMSE} = 169.15$, $R^2 = -0.257$ |
| **Perceptrón Multicapa (MLP)** | `job_93c19f099e875345` | `hidden_layers=[128, 64]`, `lr=0.01`, `epochs=100` | $\text{RMSE} = 60.13$, $R^2 = 0.720$ | **$\text{RMSE} = 55.97$, $R^2 = 0.862$** |
| **Red Convolucional (CNN)** | `job_550297ed029c40dd` / `job_b811c687deefa929` *(empate)* | `filters=16`, `lr=0.001`, `epochs=50`, `32 px / 64 px` | $\text{Accuracy} = 0.822$ | $\text{Accuracy} = 0.587\text{ (32 px)} / 0.590\text{ (64 px)}$ |

* **Análisis de regresión:** La variable `num_lidar_pts` exhibe una distribución altamente asimétrica con cola larga (mediana `4`, máximo `10,032` en entrenamiento). Los modelos lineales no capturan dicha relación no lineal ($R^2 < 0$), mientras que el **MLP `[128, 64]`** modela exitosamente las interacciones entre distancia y dimensiones alcanzando **$R^2 = 0.862$** en prueba.
* **Análisis de clasificación:** En prueba, ambas CNN rondan el $59\,\%$ de exactitud debido al tamaño reducido de `nuScenes v1.0-mini` (10 escenas), el desbalance hacia la clase `vehiculo` ($390/622 = 62.7\,\%$) y la ausencia de instancias de la clase `otros` en las 2 escenas de prueba (fila en ceros en la matriz de confusión).

### 5.2 Experimentos Adicionales (`EXP-01` a `EXP-03`)

| Experimento | Hipótesis Evaluada | Resultados Observados | Conclusión |
| :--- | :--- | :--- | :--- |
| **EXP-01**<br>Normalización en Ridge | Evaluar si escalar variables mejora Ridge (`alpha=1`) en `num_lidar_pts`. | `scaler=true`: $\text{RMSE}_{\text{test}} = 196.159$ (`0.80 s`)<br>`scaler=false`: $\text{RMSE}_{\text{test}} = 196.128$ (`0.82 s`) | **Hipótesis rechazada:** diferencia $< 0.02\,\%$; el error por cola larga domina sobre la escala con $\sim 18{,}538$ muestras. |
| **EXP-02**<br>Predicción de `speed` | Comparar Ridge (`alpha=1`) vs MLP (`[64, 32]`, `50` épocas) sobre velocidad. | Lineal: $\text{RMSE}_{\text{test}} = 2.881, R^2 = 0.086$ (`0.99 s`)<br>MLP: $\text{RMSE}_{\text{test}} = 3.271, R^2 = -0.178$ (`4.62 s`) | **Parcialmente confirmada:** variables estáticas explican $< 15\,\%$ de varianza; el MLP no generaliza a prueba ($R^2 = -0.178$). |
| **EXP-03**<br>Profundidad de CNN | Comparar `2` vs `3` capas convolucionales (`8` filtros, `32 px`, `50` épocas). | 2 capas: $\text{Acc}_{\text{val}} = 0.790, \text{Acc}_{\text{test}} = 0.555$ (`19.4 s`)<br>3 capas: $\text{Acc}_{\text{val}} = 0.726, \text{Acc}_{\text{test}} = 0.603$ (`21.2 s`) | **Resultado mixto:** 3 capas tarda $+9.3\,\%$ más pero cuadruplica la detección de peatones en prueba (`54/232` vs `13/232`). |

---

## 6. Verificación de Tolerancia a Fallos y Resiliencia (`T1–T9`)

El sistema superó la batería completa de pruebas automatizadas (`67 passed` en `pytest`) y escenarios reales de inyección de fallos en Docker Compose (`tests/chaos.py`):

| Escenario | Falla o Condición Inyectada | Comportamiento Verificado en el Clúster | Estado |
| :--- | :--- | :--- | :---: |
| **T1** | Carga completa de referencia (34 trabajos) | `34 DONE, 0 FAILED`, `0` reasignaciones, $T_{\text{par}} = 217.2980\text{ s}$. | **APROBADO** |
| **T2** | Reenvío de solicitud duplicada | El Coordinador retorna `already_existing` con los mismos `job_id` sin duplicar registros en SQLite. | **APROBADO** |
| **T3** | Verificación de atomicidad en disco | Las 34 carpetas `job_*` contienen artefactos íntegros y `0` archivos temporales residuales `.tmp-`. | **APROBADO** |
| **T4 / T7** | Caída abrupta de nodo (`docker kill node2`) en CNN | El *watchdog* marca `NODE_DOWN`, reasigna el trabajo (`attempt=2`) a `node1` y este reanuda exactamente desde el último *checkpoint* (`"resumiendo desde epoca 10 de 50"`) hasta `DONE`. | **APROBADO** |
| **T5** | Expiración por *timeout* (`TIMEOUT_SCALE=0.1`) | El nodo termina inmediatamente el proceso hijo mediante `multiprocessing` (`terminate/kill`) sin dejar procesos zombis, un relevo completa la tarea y 4 entregas tardías se descartan (`duplicates_discarded`). | **APROBADO** |
| **T6** | Reinicio del Coordinador (`restart`) a mitad de corrida | La base SQLite en modo WAL conserva intactos los trabajos `DONE`, los 4 nodos se re-registran automáticamente (`UP`) y el lote concluye sin pérdida de progreso. | **APROBADO** |
| **T9** | 3 fallos consecutivos en un mismo nodo (`breaker`) | Se abre el *Circuit Breaker* (`breaker OPEN`), el nodo pasa a estado `DEGRADED` en el Dashboard y queda excluido temporalmente del despacho mientras los nodos sanos siguen operando. | **APROBADO** |

---

## 7. Conclusiones

1. **Escalabilidad efectiva bajo restricciones reales:** La arquitectura Maestro–Trabajador sobre gRPC y SQLite WAL permitió reducir en **$64.32\,\%$** el tiempo de entrenamiento de una malla heterogénea de modelos de aprendizaje automático sobre 4 nodos contenerizados.
2. **Importancia del aislamiento de procesos y hilos:** En entornos contenerizados con cuotas estrictas de CPU, combinar aislamiento por procesos (`multiprocessing`) con el control explícito de hilos de librerías numéricas (`OMP_NUM_THREADS=1`) resultó determinante para evitar contención y garantizar cancelaciones limpias sin degradar el resto del clúster.
3. **Resiliencia comprobada:** La combinación de identificadores deterministas `SHA-256`, escrituras atómicas, *checkpoints* por época, *watchdog* de *heartbeats* y *Circuit Breaker* aseguró continuidad operativa y cero pérdida de datos ante caídas de nodos, tiempos excedidos y reinicios del Coordinador.

