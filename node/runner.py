"""Ejecución aislada de un trabajo con escritura atómica (dueño: Enrique).

Flujo de run_job():
  1. Si results/<job_id>/ ya existe, otro nodo ya ganó: no se entrena de nuevo
     y se regresan sus métricas (duplicate=True). Idempotencia.
  2. Entrena en una carpeta temporal propia:
        results/<job_id>.tmp-<node_id>-<attempt>/
     con checkpoints en checkpoints/<job_id>/ (compartidos entre nodos para
     que un nodo nuevo reanude donde se quedó el que se cayó).
  3. Al terminar, renombra la carpeta temporal a results/<job_id>/ con
     os.rename (atómico en el mismo disco). Si en ese instante otro nodo ya
     publicó su resultado, se borra la temporal y gana el resultado existente.
  4. Si el trabajo se cancela (cancel_job_ids) mientras entrena o falla, se
     borra la temporal: nunca quedan carpetas .tmp- de basura.
  5. Si la cancelación llega cuando el entrenamiento YA terminó (nodo lento,
     SIMULATE_SLOW), el resultado se publica y se regresa con late=True para
     reportarlo: el coordinador lo descarta como obsoleto (prueba T5,
     duplicates_discarded >= 1).
  6. Al publicar (o al encontrar ya publicado) el resultado, se borran las
     carpetas .tmp- de ESE job_id de intentos ANTERIORES (p. ej. un nodo
     muerto con docker kill no alcanza a limpiar la suya). Nunca las de
     intentos posteriores: otro nodo puede seguir entrenando ahí (T3).
  7. Si existe checkpoints/<job_id>/ckpt.pt, el trabajo se está retomando:
     se registra "resumiendo desde epoca N" con el job_id (prueba T7).
  8. El entrenamiento corre en un PROCESO hijo (multiprocessing "spawn"). Al
     cancelar se mata el proceso (terminate/kill): el CPU se libera al
     instante, aunque el pipeline esté a la mitad de una época (p. ej. un
     Lasso de 100 s). Con un hilo eso era imposible y el trabajo cancelado
     seguía comiendo CPU y alentando a los siguientes.

Los pipelines (pipelines/lineal.py, mlp.py, cnn.py) se cargan por nombre y
deben cumplir la interfaz run(config, seed, data_dir, out_dir, ckpt_dir,
progress_cb) de la Sección 7.4.
"""

import importlib
import json
import logging
import multiprocessing
import os
import queue
import shutil
import time
import traceback

log = logging.getLogger(__name__)

MODEL_FILES = ("model.joblib", "model.pt")
CKPT_NAME = "ckpt.pt"


class JobCancelled(Exception):
    """El coordinador reasignó el trabajo; este nodo debe abandonarlo."""


def load_pipeline(model_type):
    """Devuelve la función run del pipeline: pipelines/<model_type>.py."""
    modulo = importlib.import_module(f"pipelines.{model_type}")
    return modulo.run


def tmp_dir_for(results_dir, job_id, node_id, attempt):
    return os.path.join(results_dir, f"{job_id}.tmp-{node_id}-{attempt}")


def _leer_resultado(final_dir):
    with open(os.path.join(final_dir, "metrics.json"), encoding="utf-8") as f:
        metrics = json.load(f)
    model_path = ""
    for nombre in MODEL_FILES:
        ruta = os.path.join(final_dir, nombre)
        if os.path.exists(ruta):
            model_path = ruta
            break
    return metrics, model_path


def _borrar(ruta):
    shutil.rmtree(ruta, ignore_errors=True)


def _intento_de(nombre, prefijo):
    """'job_x.tmp-chaos-lento-3' -> 3 (el node_id puede traer guiones). None si no se entiende."""
    resto = nombre[len(prefijo):]
    _, _, intento = resto.rpartition("-")
    return int(intento) if intento.isdigit() else None


def limpiar_temporales(results_dir, job_id, attempt):
    """Borra results/<job_id>.tmp-*-<k> con k < attempt.

    Solo se llama con el resultado final ya publicado. Se limitan a intentos
    ANTERIORES porque esos nodos ya perdieron el trabajo (murieron o el
    coordinador se los quitó). Un intento posterior puede seguir entrenando en
    otro nodo: si un nodo tardío borrara esa carpeta, ese nodo fallaría.
    """
    prefijo = f"{job_id}.tmp-"
    borradas = []
    try:
        nombres = os.listdir(results_dir)
    except FileNotFoundError:
        return borradas
    for nombre in nombres:
        if not nombre.startswith(prefijo):
            continue
        k = _intento_de(nombre, prefijo)
        if k is not None and k < int(attempt):
            _borrar(os.path.join(results_dir, nombre))
            borradas.append(nombre)
    if borradas:
        log.info("%s: limpiadas %d carpetas temporales de intentos anteriores: %s",
                 job_id, len(borradas), ", ".join(sorted(borradas)))
    return borradas


def _esperar_lento(segundos, cancel_event):
    """Retraso artificial de SIMULATE_SLOW. Devuelve True si llegó la cancelación."""
    if segundos <= 0:
        return bool(cancel_event is not None and cancel_event.is_set())
    if cancel_event is None:
        time.sleep(segundos)
        return False
    return cancel_event.wait(segundos)


POLL_S = 0.2           # cada cuánto revisa el proceso padre la cola y la cancelación
GRACIA_TERMINATE_S = 3


def _proceso_hijo(modulo, kwargs, cola):
    """Corre dentro del proceso hijo: entrena y manda progreso/resultado por la cola."""
    try:
        run = importlib.import_module(modulo).run

        def progreso(epoch, total_epochs, loss):
            cola.put(("progreso", int(epoch), int(total_epochs), float(loss)))

        metrics = run(progress_cb=progreso, **kwargs)
        cola.put(("ok", metrics))
    except BaseException as error:  # noqa: BLE001 - se reporta al padre
        cola.put(("error", f"{type(error).__name__}: {error}", traceback.format_exc()))


def _matar(proc):
    if proc.is_alive():
        proc.terminate()
        proc.join(GRACIA_TERMINATE_S)
    if proc.is_alive():
        proc.kill()
        proc.join(GRACIA_TERMINATE_S)


def _entrenar_en_proceso(modulo, kwargs, progreso, cancel_event, nombre):
    """Entrena en un proceso hijo. Si se cancela antes de la última época, lo mata."""
    ctx = multiprocessing.get_context("spawn")  # spawn: seguro con gRPC y torch (no fork)
    cola = ctx.Queue()
    proc = ctx.Process(target=_proceso_hijo, args=(modulo, kwargs, cola), name=nombre)
    proc.start()
    ultima_epoca = False
    try:
        while True:
            try:
                msg = cola.get(timeout=POLL_S)
            except queue.Empty:
                if cancel_event is not None and cancel_event.is_set() and not ultima_epoca:
                    raise JobCancelled()
                if proc.is_alive():
                    continue
                try:  # el hijo pudo terminar justo después de escribir en la cola
                    msg = cola.get(timeout=1.0)
                except queue.Empty:
                    raise RuntimeError(
                        f"el proceso del pipeline terminó sin resultado (código {proc.exitcode})")
            tipo = msg[0]
            if tipo == "progreso":
                _, epoch, total, loss = msg
                ultima_epoca = epoch >= total
                progreso(epoch, total, loss)  # puede lanzar JobCancelled
            elif tipo == "ok":
                return msg[1]
            elif tipo == "error":
                log.error("%s: el pipeline falló en el proceso hijo:\n%s", nombre, msg[2])
                raise RuntimeError(msg[1])
    except BaseException:
        _matar(proc)
        raise
    finally:
        proc.join(GRACIA_TERMINATE_S)
        _matar(proc)
        cola.cancel_join_thread()
        cola.close()


def run_job(job_id, model_type, config, seed, attempt, *, node_id,
            data_dir, results_dir, checkpoint_dir, progress_cb=None,
            cancel_event=None, simulate_slow=0.0, pipeline_loader=load_pipeline,
            pipeline_module=None):
    """Ejecuta un trabajo y publica su resultado de forma atómica.

    Devuelve dict con: metrics, model_path, train_seconds, result_dir, duplicate.
    Lanza JobCancelled si se canceló, o la excepción del pipeline si falló.
    """
    final_dir = os.path.join(results_dir, job_id)
    os.makedirs(results_dir, exist_ok=True)

    if os.path.isdir(final_dir):
        log.info("%s ya tiene resultado publicado; no se re-entrena", job_id)
        limpiar_temporales(results_dir, job_id, attempt)
        metrics, model_path = _leer_resultado(final_dir)
        return {
            "metrics": metrics,
            "model_path": model_path,
            "train_seconds": float(metrics.get("train_seconds", 0.0)),
            "result_dir": final_dir,
            "duplicate": True,
            "late": False,
        }

    tmp_dir = tmp_dir_for(results_dir, job_id, node_id, attempt)
    _borrar(tmp_dir)  # restos de una ejecución anterior de este mismo intento
    os.makedirs(tmp_dir)
    ckpt_dir = os.path.join(checkpoint_dir, job_id)
    os.makedirs(ckpt_dir, exist_ok=True)
    reanudando = os.path.exists(os.path.join(ckpt_dir, CKPT_NAME))
    if reanudando:
        log.info("%s (intento %s): checkpoint encontrado en %s; se retoma el entrenamiento",
                 job_id, attempt, ckpt_dir)
    primera = {"pendiente": reanudando}

    def progreso(epoch, total_epochs, loss):
        if primera["pendiente"]:
            primera["pendiente"] = False
            log.info("%s: resumiendo desde epoca %d de %d (intento %s, nodo %s)",
                     job_id, epoch - 1, total_epochs, attempt, node_id)
        # Cancelar solo si quedan épocas: en la última el modelo ya está listo
        # y se reporta como resultado tardío (ver punto 5 arriba).
        if cancel_event is not None and cancel_event.is_set() and epoch < total_epochs:
            raise JobCancelled()
        if progress_cb is not None:
            progress_cb(epoch, total_epochs, loss)

    try:
        if cancel_event is not None and cancel_event.is_set():
            raise JobCancelled()
        kwargs = {"config": config, "seed": seed, "data_dir": data_dir,
                  "out_dir": tmp_dir, "ckpt_dir": ckpt_dir}
        inicio = time.perf_counter()
        if pipeline_module is None and pipeline_loader is not load_pipeline:
            # Pruebas con pipelines falsos en memoria: mismo hilo, sin proceso.
            metrics = pipeline_loader(model_type)(progress_cb=progreso, **kwargs)
        else:
            modulo = pipeline_module or f"pipelines.{model_type}"
            metrics = _entrenar_en_proceso(modulo, kwargs, progreso, cancel_event,
                                           nombre=f"{job_id}-i{attempt}")
        segundos = time.perf_counter() - inicio
        # SIMULATE_SLOW: retraso artificial antes de reportar (prueba T5).
        # El entrenamiento ya terminó: si llega la cancelación, se deja de
        # esperar y se reporta igual para que el coordinador lo descarte.
        late = _esperar_lento(simulate_slow, cancel_event)
        if late:
            log.warning("%s: resultado tardío (el coordinador ya lo reasignó); "
                        "se reporta para que lo descarte", job_id)
    except BaseException:
        _borrar(tmp_dir)
        raise

    if not os.path.exists(os.path.join(tmp_dir, "metrics.json")):
        with open(os.path.join(tmp_dir, "metrics.json"), "w", encoding="utf-8") as f:
            json.dump(metrics, f)

    try:
        os.rename(tmp_dir, final_dir)
        duplicate = False
    except OSError:
        if not os.path.isdir(final_dir):
            _borrar(tmp_dir)
            raise
        # Otro nodo publicó primero: se respeta su resultado.
        log.info("%s ya fue publicado por otro nodo; se descarta la copia local", job_id)
        _borrar(tmp_dir)
        duplicate = True

    limpiar_temporales(results_dir, job_id, attempt)
    metrics, model_path = _leer_resultado(final_dir)
    return {
        "metrics": metrics,
        "model_path": model_path,
        "train_seconds": float(metrics.get("train_seconds", segundos)),
        "result_dir": final_dir,
        "duplicate": duplicate,
        "late": late,
    }
