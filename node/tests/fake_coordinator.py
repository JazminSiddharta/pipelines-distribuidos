"""Coordinador falso por gRPC para probar el nodo sin el de Jazmín (dueño: Enrique).

Sirve una lista fija de trabajos en memoria con el mismo contrato
(shared/pipelines.proto). Sirve para pytest y para probar a mano:

    # terminal 1
    python -m node.tests.fake_coordinator --port 50051 --jobs 6
    # terminal 2 (FAKE_MODE=1 para que los pipelines respondan rápido)
    $env:FAKE_MODE="1"; python -m node.main          (PowerShell)
    FAKE_MODE=1 python -m node.main                  (macOS/Linux)

Opciones para pruebas de fallas:
    fail_first=N   las primeras N llamadas responden UNAVAILABLE (prueba retry)
    forget_node()  el siguiente Heartbeat responde known=false (reinicio)
    cancel(job_id) el siguiente Heartbeat pide abortar ese trabajo
"""

import argparse
import json
import threading
import time
from concurrent import futures

import grpc

from shared import pipelines_pb2 as pb2
from shared import pipelines_pb2_grpc as pb2_grpc

TRABAJOS_DEMO = [
    ("lineal", {"regularizer": "ridge", "alpha": 0.1}),
    ("lineal", {"regularizer": "lasso", "alpha": 1.0}),
    ("mlp", {"hidden_layers": [64, 32], "learning_rate": 0.001, "epochs": 3}),
    ("cnn", {"filters": 8, "learning_rate": 0.001, "epochs": 2, "image_size": 32}),
]


class FakeCoordinator(pb2_grpc.CoordinatorServicer):
    def __init__(self, jobs=None, fail_first=0):
        self.lock = threading.Lock()
        self.pending = []
        self.fail_left = fail_first
        self.nodes = set()
        self.registrations = []
        self.heartbeats = []
        self.progress = []
        self.results = {}
        self.pull_requests = []
        self._forget = False
        self._cancel = []
        for i, (tipo, config) in enumerate(jobs or []):
            self.add_job(f"job_fake{i:02d}", tipo, config)

    # --------------------------------------------------- control desde pruebas
    def add_job(self, job_id, model_type, config, attempt=1):
        with self.lock:
            self.pending.append(pb2.JobAssignment(
                job_id=job_id, model_type=model_type,
                config_json=json.dumps(config), seed=42,
                data_version="nuscenes-mini-v1.0-split-v1",
                timeout_s=60, attempt=attempt,
            ))

    def forget_node(self):
        with self.lock:
            self._forget = True
            self.nodes.clear()

    def cancel(self, job_id):
        with self.lock:
            self._cancel.append(job_id)

    def _maybe_fail(self, context):
        with self.lock:
            if self.fail_left > 0:
                self.fail_left -= 1
                fallar = True
            else:
                fallar = False
        if fallar:
            context.abort(grpc.StatusCode.UNAVAILABLE, "falla simulada")

    # ---------------------------------------------------------- RPC de nodos
    def RegisterNode(self, request, context):
        self._maybe_fail(context)
        with self.lock:
            self.nodes.add(request.node_id)
            self.registrations.append(request.node_id)
        return pb2.RegisterNodeResponse(ok=True)

    def Heartbeat(self, request, context):
        self._maybe_fail(context)
        with self.lock:
            self.heartbeats.append(list(request.running_job_ids))
            known = request.node_id in self.nodes and not self._forget
            self._forget = False
            cancel, self._cancel = self._cancel, []
        return pb2.HeartbeatResponse(known=known, cancel_job_ids=cancel)

    def PullJob(self, request, context):
        self._maybe_fail(context)
        libres = {"lineal": request.free_lineal, "mlp": request.free_mlp,
                  "cnn": request.free_cnn}
        with self.lock:
            self.pull_requests.append(libres)
            for i, job in enumerate(self.pending):
                if libres.get(job.model_type, 0) > 0:
                    self.pending.pop(i)
                    return pb2.PullJobResponse(has_job=True, job=job)
        return pb2.PullJobResponse(has_job=False)

    def ReportProgress(self, request, context):
        with self.lock:
            self.progress.append((request.job_id, request.epoch, request.total_epochs))
        return pb2.Ack(accepted=True)

    def ReportResult(self, request, context):
        self._maybe_fail(context)
        with self.lock:
            if request.job_id in self.results:
                return pb2.Ack(accepted=False, detail="duplicado")
            self.results[request.job_id] = request
        return pb2.Ack(accepted=True)


def serve(port=0, jobs=None, fail_first=0):
    """Arranca el servidor. Devuelve (server, servicer, puerto_real)."""
    servicer = FakeCoordinator(jobs=jobs, fail_first=fail_first)
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=8))
    pb2_grpc.add_CoordinatorServicer_to_server(servicer, server)
    puerto = server.add_insecure_port(f"localhost:{port}")
    server.start()
    return server, servicer, puerto


def main():
    parser = argparse.ArgumentParser(description="Coordinador falso (gRPC)")
    parser.add_argument("--port", type=int, default=50051)
    parser.add_argument("--jobs", type=int, default=len(TRABAJOS_DEMO),
                        help="cuántos trabajos de demo servir")
    args = parser.parse_args()
    jobs = [TRABAJOS_DEMO[i % len(TRABAJOS_DEMO)] for i in range(args.jobs)]
    server, servicer, puerto = serve(args.port, jobs)
    print(f"Coordinador falso en localhost:{puerto} con {len(jobs)} trabajos")
    try:
        while True:
            time.sleep(2)
            with servicer.lock:
                print(f"nodos={sorted(servicer.nodes)} pendientes={len(servicer.pending)} "
                      f"terminados={len(servicer.results)}")
    except KeyboardInterrupt:
        server.stop(0)


if __name__ == "__main__":
    main()
