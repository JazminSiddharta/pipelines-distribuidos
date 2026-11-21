"""Agente del nodo: cliente gRPC del coordinador (dueño: Enrique).

Recicla la estructura de worker/main.py de Invernodo (registro, hilo de
heartbeat con re-registro automático, ciclo de pedir trabajo), cambiando
HTTP/requests por gRPC con call_with_retry y agregando Bulkhead, ejecución
en paralelo, cancelación y escritura atómica.

Hilos:
  - heartbeat: cada HEARTBEAT_INTERVAL_S manda Heartbeat con los trabajos que
    está corriendo. Si el coordinador responde known=false (se reinició), se
    vuelve a registrar. Si manda cancel_job_ids, aborta esos trabajos.
  - principal (pull): cada PULL_POLL_S, si hay lugar en el Bulkhead, pide
    trabajo con PullJob(free_lineal, free_mlp, free_cnn).
  - un hilo por trabajo: ejecuta node.runner.run_job, reporta progreso por
    época y al final ReportResult.

El nodo nunca abre puertos: solo es cliente (patrón consumidores competidores).
"""

import json
import logging
import os
import threading

import grpc

from node.bulkhead import Bulkhead
from node.runner import JobCancelled, run_job
from shared import pipelines_pb2 as pb2
from shared.constants import HEARTBEAT_INTERVAL_S, PULL_POLL_S, RPC_DEADLINE_S
from shared.retry import call_with_retry

log = logging.getLogger(__name__)


class NodeAgent:
    def __init__(self, stub, *, node_id, data_dir, results_dir, checkpoint_dir,
                 ready_file=None, simulate_slow=0.0, bulkhead=None,
                 runner=run_job, heartbeat_s=HEARTBEAT_INTERVAL_S,
                 poll_s=PULL_POLL_S, deadline_s=RPC_DEADLINE_S):
        self.stub = stub
        self.node_id = node_id
        self.data_dir = data_dir
        self.results_dir = results_dir
        self.checkpoint_dir = checkpoint_dir
        self.ready_file = ready_file
        self.simulate_slow = simulate_slow
        self.bulkhead = bulkhead or Bulkhead()
        self.runner = runner
        self.heartbeat_s = heartbeat_s
        self.poll_s = poll_s
        self.deadline_s = deadline_s

        self.stop_event = threading.Event()
        self.registered = threading.Event()
        self._lock = threading.Lock()
        self._running = {}  # (job_id, attempt) -> threading.Event de cancelación
        self._threads = []

    # ------------------------------------------------------------- utilidades
    def _rpc(self, metodo, request, **opciones):
        return call_with_retry(metodo, request, timeout=self.deadline_s, **opciones)

    def running_job_ids(self):
        with self._lock:
            return sorted({job_id for job_id, _ in self._running})

    def _write_ready(self):
        if not self.ready_file:
            return
        carpeta = os.path.dirname(self.ready_file)
        if carpeta:
            os.makedirs(carpeta, exist_ok=True)
        with open(self.ready_file, "w", encoding="utf-8") as f:
            f.write(self.node_id)

    # --------------------------------------------------------------- registro
    def register(self):
        """RegisterNode. Devuelve True si el coordinador lo aceptó."""
        try:
            resp = self._rpc(self.stub.RegisterNode,
                             pb2.RegisterNodeRequest(node_id=self.node_id))
        except grpc.RpcError as error:
            log.warning("No se pudo registrar %s: %s", self.node_id, _codigo(error))
            return False
        if not resp.ok:
            log.warning("El coordinador rechazó el registro de %s", self.node_id)
            return False
        self.registered.set()
        self._write_ready()
        log.info("Nodo %s registrado", self.node_id)
        return True

    # -------------------------------------------------------------- heartbeat
    def heartbeat_once(self):
        """Un ciclo de heartbeat (o de registro si todavía no está registrado)."""
        if not self.registered.is_set():
            self.register()
            return
        request = pb2.HeartbeatRequest(node_id=self.node_id,
                                       running_job_ids=self.running_job_ids())
        try:
            # 2 intentos como máximo: el siguiente latido llega en 2 s de todos modos
            resp = self._rpc(self.stub.Heartbeat, request, max_attempts=2)
        except grpc.RpcError as error:
            log.warning("Heartbeat falló: %s", _codigo(error))
            return
        if not resp.known:
            log.warning("El coordinador no conoce a %s (¿se reinició?); re-registrando",
                        self.node_id)
            self.registered.clear()
            self.register()
        for job_id in resp.cancel_job_ids:
            self.cancel(job_id)

    def _heartbeat_loop(self):
        while not self.stop_event.is_set():
            try:
                self.heartbeat_once()
            except Exception:
                log.exception("Error inesperado en heartbeat")
            self.stop_event.wait(self.heartbeat_s)

    def cancel(self, job_id, menor_que=None, motivo="reasignado por el coordinador"):
        """Cancela los intentos locales de job_id (solo los < menor_que si se indica)."""
        with self._lock:
            objetivo = [(clave, ev) for clave, ev in self._running.items()
                        if clave[0] == job_id and (menor_que is None or clave[1] < menor_que)]
        for (jid, intento), evento in objetivo:
            if not evento.is_set():
                log.warning("Cancelando %s intento %s (%s)", jid, intento, motivo)
                evento.set()

    # ------------------------------------------------------------------- pull
    def pull_once(self):
        """Pide un trabajo si hay lugar. Devuelve True si arrancó uno."""
        if not self.registered.is_set():
            return False
        libres = self.bulkhead.free_slots()
        if not any(libres.values()):
            return False
        request = pb2.PullJobRequest(
            node_id=self.node_id,
            free_lineal=libres.get("lineal", 0),
            free_mlp=libres.get("mlp", 0),
            free_cnn=libres.get("cnn", 0),
        )
        try:
            resp = self._rpc(self.stub.PullJob, request)
        except grpc.RpcError as error:
            log.warning("PullJob falló: %s", _codigo(error))
            return False
        if not resp.has_job:
            return False
        return self._start(resp.job)

    def _start(self, job):
        if not self.bulkhead.try_acquire(job.model_type):
            # No debería pasar porque mandamos los lugares libres; el
            # coordinador lo reasignará por timeout.
            log.error("Sin lugar para %s (%s); se ignora", job.job_id, job.model_type)
            return False
        # Si el coordinador nos da un intento NUEVO de un trabajo que aún corre aquí,
        # el intento viejo ya no vale: se mata para no pisarse ni gastar CPU.
        self.cancel(job.job_id, menor_que=job.attempt, motivo=f"llegó el intento {job.attempt}")
        evento = threading.Event()
        with self._lock:
            self._running[(job.job_id, job.attempt)] = evento
        hilo = threading.Thread(target=self._execute, args=(job, evento),
                                name=f"job-{job.job_id}", daemon=True)
        self._threads.append(hilo)
        hilo.start()
        log.info("Trabajo %s (%s) asignado, intento %d", job.job_id,
                 job.model_type, job.attempt)
        return True

    # --------------------------------------------------------------- ejecución
    def _report_progress(self, job_id, epoch, total_epochs, loss):
        request = pb2.ProgressReport(node_id=self.node_id, job_id=job_id,
                                     epoch=epoch, total_epochs=total_epochs,
                                     loss=float(loss))
        try:
            self._rpc(self.stub.ReportProgress, request, max_attempts=2)
        except grpc.RpcError as error:
            # El progreso es informativo: si se pierde uno no pasa nada.
            log.warning("ReportProgress falló: %s", _codigo(error))

    def _report_result(self, job, success, resultado=None, error=""):
        resultado = resultado or {}
        request = pb2.ResultReport(
            node_id=self.node_id,
            job_id=job.job_id,
            attempt=job.attempt,
            success=success,
            metrics_json=json.dumps(resultado.get("metrics", {})),
            model_path=resultado.get("model_path", ""),
            train_seconds=float(resultado.get("train_seconds", 0.0)),
            error=error,
        )
        try:
            ack = self._rpc(self.stub.ReportResult, request)
            if not ack.accepted:
                log.info("Resultado de %s descartado por el coordinador: %s",
                         job.job_id, ack.detail)
        except grpc.RpcError as err:
            log.error("No se pudo reportar %s: %s", job.job_id, _codigo(err))

    def _execute(self, job, evento):
        try:
            config = json.loads(job.config_json) if job.config_json else {}
            resultado = self.runner(
                job.job_id, job.model_type, config, job.seed, job.attempt,
                node_id=self.node_id,
                data_dir=self.data_dir,
                results_dir=self.results_dir,
                checkpoint_dir=self.checkpoint_dir,
                progress_cb=lambda e, t, l: self._report_progress(job.job_id, e, t, l),
                cancel_event=evento,
                simulate_slow=self.simulate_slow,
            )
            self._report_result(job, True, resultado)
            nota = ""
            if resultado.get("late"):
                nota = " (resultado tardío, reportado para que el coordinador lo descarte)"
            elif resultado.get("duplicate"):
                nota = " (ya existía)"
            log.info("Trabajo %s terminado%s", job.job_id, nota)
        except JobCancelled:
            log.info("Trabajo %s abortado; no se reporta", job.job_id)
        except Exception as error:
            log.exception("Trabajo %s falló", job.job_id)
            self._report_result(job, False, error=f"{type(error).__name__}: {error}")
        finally:
            with self._lock:
                self._running.pop((job.job_id, job.attempt), None)
            self.bulkhead.release(job.model_type)

    # ------------------------------------------------------------ ciclo vida
    def start(self):
        """Arranca el hilo de heartbeat (que también hace el registro)."""
        hilo = threading.Thread(target=self._heartbeat_loop, name="heartbeat",
                                daemon=True)
        hilo.start()
        self._threads.append(hilo)

    def run_forever(self):
        """Bucle principal: pide trabajo hasta que se llame a stop()."""
        self.start()
        while not self.stop_event.is_set():
            try:
                if self.pull_once():
                    continue  # quizá cabe otro: pedir de inmediato
            except Exception:
                log.exception("Error inesperado en el ciclo de pull")
            self.stop_event.wait(self.poll_s)

    def stop(self, timeout=5):
        self.stop_event.set()
        for job_id in self.running_job_ids():
            self.cancel(job_id)
        for hilo in self._threads:
            hilo.join(timeout=timeout)
        if self.ready_file and os.path.exists(self.ready_file):
            os.remove(self.ready_file)


def _codigo(error):
    code = getattr(error, "code", None)
    try:
        return code().name if callable(code) else str(error)
    except Exception:
        return str(error)
