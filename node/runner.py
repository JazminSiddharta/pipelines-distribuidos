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
  4. Si el trabajo se cancela (cancel_job_ids) o falla, se borra la temporal:
     nunca quedan carpetas .tmp- de basura.

Los pipelines (pipelines/lineal.py, mlp.py, cnn.py) se cargan por nombre y
deben cumplir la interfaz run(config, seed, data_dir, out_dir, ckpt_dir,
progress_cb) de la Sección 7.4.
"""

import importlib
import json
import logging
import os
import shutil
import time

log = logging.getLogger(__name__)

MODEL_FILES = ("model.joblib", "model.pt")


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


def _dormir_cancelable(segundos, cancel_event):
    """time.sleep que se interrumpe si llega la cancelación."""
    if segundos <= 0:
        return
    if cancel_event is None:
        time.sleep(segundos)
    elif cancel_event.wait(segundos):
        raise JobCancelled()


def run_job(job_id, model_type, config, seed, attempt, *, node_id,
            data_dir, results_dir, checkpoint_dir, progress_cb=None,
            cancel_event=None, simulate_slow=0.0, pipeline_loader=load_pipeline):
    """Ejecuta un trabajo y publica su resultado de forma atómica.

    Devuelve dict con: metrics, model_path, train_seconds, result_dir, duplicate.
    Lanza JobCancelled si se canceló, o la excepción del pipeline si falló.
    """
    final_dir = os.path.join(results_dir, job_id)
    os.makedirs(results_dir, exist_ok=True)

    if os.path.isdir(final_dir):
        log.info("%s ya tiene resultado publicado; no se re-entrena", job_id)
        metrics, model_path = _leer_resultado(final_dir)
        return {
            "metrics": metrics,
            "model_path": model_path,
            "train_seconds": float(metrics.get("train_seconds", 0.0)),
            "result_dir": final_dir,
            "duplicate": True,
        }

    tmp_dir = tmp_dir_for(results_dir, job_id, node_id, attempt)
    _borrar(tmp_dir)  # restos de una ejecución anterior de este mismo intento
    os.makedirs(tmp_dir)
    ckpt_dir = os.path.join(checkpoint_dir, job_id)
    os.makedirs(ckpt_dir, exist_ok=True)

    def progreso(epoch, total_epochs, loss):
        if cancel_event is not None and cancel_event.is_set():
            raise JobCancelled()
        if progress_cb is not None:
            progress_cb(epoch, total_epochs, loss)

    try:
        if cancel_event is not None and cancel_event.is_set():
            raise JobCancelled()
        run = pipeline_loader(model_type)
        inicio = time.perf_counter()
        metrics = run(
            config=config,
            seed=seed,
            data_dir=data_dir,
            out_dir=tmp_dir,
            ckpt_dir=ckpt_dir,
            progress_cb=progreso,
        )
        segundos = time.perf_counter() - inicio
        # SIMULATE_SLOW: retraso artificial antes de reportar (prueba T5)
        _dormir_cancelable(simulate_slow, cancel_event)
        if cancel_event is not None and cancel_event.is_set():
            raise JobCancelled()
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

    metrics, model_path = _leer_resultado(final_dir)
    return {
        "metrics": metrics,
        "model_path": model_path,
        "train_seconds": float(metrics.get("train_seconds", segundos)),
        "result_dir": final_dir,
        "duplicate": duplicate,
    }
