"""Coordinador falso para probar el CLI sin el coordinador real.

Uso (desde la raiz del repo, con el entorno activo):
    python -m client.fake_server                       # puerto 50051
    python -m client.fake_server --unavailable-first 2 # las 2 primeras llamadas fallan (prueba reintentos)

Implementa los RPC que usa el CLI (SubmitRequest, GetJobStatus, GetResult,
ListJobs, GetBestResult, GetSnapshot). Los trabajos pasan solos de PENDING a
RUNNING y a DONE en pocos segundos. Usa shared/ids.py para los ids, asi que
enviar la misma peticion dos veces da already_existing igual al total.
"""
import argparse
import hashlib
import itertools
import json
import threading
import time
from concurrent import futures

import grpc

from shared import pipelines_pb2 as pb, pipelines_pb2_grpc as rpc
from shared.constants import DATA_VERSION, MODEL_TYPES
from shared.ids import make_job_id, make_request_id

DURATION_S = {"lineal": 2.0, "mlp": 4.0, "cnn": 6.0}
QUEUE_S = 0.5
FAKE_NODES = ["fake-node1", "fake-node2"]


def expand(model_type: str, base_config: dict, grid_search: bool, grid: dict) -> list:
    if not grid_search or not grid:
        return [dict(base_config)]
    keys = list(grid)
    configs = []
    for values in itertools.product(*(grid[k] for k in keys)):
        cfg = dict(base_config)
        cfg.update(zip(keys, values))
        configs.append(cfg)
    return configs


def fake_metrics(job_id: str, model_type: str, config: dict) -> dict:
    # Deterministas a partir del job_id: el mismo trabajo siempre da lo mismo.
    h = int(hashlib.sha256(job_id.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    if model_type == "cnn":
        return {"acc_val": round(0.70 + 0.15 * h, 4), "acc_test": round(0.68 + 0.15 * h, 4),
                "confusion_matrix_test": [[50, 2, 3], [1, 20, 0], [4, 1, 15]],
                "train_seconds": DURATION_S[model_type]}
    return {"rmse_val": round(3.5 + 1.5 * h, 4), "r2_val": round(0.7 - 0.2 * h, 4),
            "rmse_test": round(3.7 + 1.5 * h, 4), "r2_test": round(0.68 - 0.2 * h, 4),
            "train_seconds": DURATION_S[model_type]}


class FakeCoordinator(rpc.CoordinatorServicer):
    def __init__(self, unavailable_first: int = 0):
        self.lock = threading.Lock()
        self.jobs = {}
        self.node_turn = itertools.cycle(FAKE_NODES)
        self.unavailable_left = unavailable_first

    # -- utilidades -------------------------------------------------------
    def _maybe_unavailable(self, context):
        with self.lock:
            if self.unavailable_left > 0:
                self.unavailable_left -= 1
                context.abort(grpc.StatusCode.UNAVAILABLE, "fallo simulado (--unavailable-first)")

    def _refresh(self, job: dict):
        """Calcula el estado segun el tiempo transcurrido desde que se envio."""
        if job["state"] == "DONE":
            return
        elapsed = time.time() - job["created"]
        duration = DURATION_S[job["model_type"]]
        if elapsed < QUEUE_S:
            return
        if job["state"] == "PENDING":
            job.update(state="RUNNING", node_id=next(self.node_turn), attempts=1)
        progress = min(1.0, (elapsed - QUEUE_S) / duration)
        if job["total_epochs"]:
            job["epoch"] = int(progress * job["total_epochs"])
            job["last_loss"] = round(2.0 * (1 - progress) + 0.1, 4)
        if progress >= 1.0:
            job["state"] = "DONE"
            job["metrics"] = fake_metrics(job["job_id"], job["model_type"], job["config"])

    def _get(self, job_id: str, context) -> dict:
        job = self.jobs.get(job_id)
        if job is None:
            context.abort(grpc.StatusCode.NOT_FOUND, f"job_id desconocido: {job_id}")
        self._refresh(job)
        return job

    @staticmethod
    def _status(job: dict) -> pb.JobStatus:
        return pb.JobStatus(job_id=job["job_id"], state=job["state"], model_type=job["model_type"],
                            config_json=json.dumps(job["config"]), attempts=job["attempts"],
                            node_id=job["node_id"], epoch=job["epoch"],
                            total_epochs=job["total_epochs"], last_loss=job["last_loss"],
                            request_id=job["request_id"], experiment_id=job["experiment_id"])

    @staticmethod
    def _result(job: dict) -> pb.JobResult:
        metrics = job.get("metrics")
        ext = "model.joblib" if job["model_type"] == "lineal" else "model.pt"
        return pb.JobResult(job_id=job["job_id"], state=job["state"],
                            metrics_json=json.dumps(metrics) if metrics else "",
                            model_path=f"results/{job['job_id']}/{ext}" if metrics else "",
                            train_seconds=metrics["train_seconds"] if metrics else 0.0,
                            node_id=job["node_id"])

    # -- RPC del CLI --------------------------------------------------------
    def SubmitRequest(self, request, context):
        self._maybe_unavailable(context)
        if request.model_type not in MODEL_TYPES:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT,
                          f"modelo no soportado: {request.model_type!r} (validos: {MODEL_TYPES})")
        base = json.loads(request.base_config_json or "{}")
        grid = json.loads(request.grid_json or "{}")
        configs = expand(request.model_type, base, request.grid_search, grid)
        job_ids = [make_job_id(request.model_type, c, DATA_VERSION, request.seed) for c in configs]
        request_id = make_request_id(job_ids)
        existing = 0
        with self.lock:
            for job_id, cfg in zip(job_ids, configs):
                if job_id in self.jobs:
                    existing += 1
                    continue
                self.jobs[job_id] = {
                    "job_id": job_id, "state": "PENDING", "model_type": request.model_type,
                    "config": cfg, "attempts": 0, "node_id": "", "epoch": 0,
                    "total_epochs": int(cfg.get("epochs", 0)), "last_loss": 0.0,
                    "request_id": request_id, "experiment_id": request.experiment_id,
                    "created": time.time(),
                }
        return pb.SubmitResponse(request_id=request_id, job_ids=job_ids, already_existing=existing)

    def GetJobStatus(self, request, context):
        self._maybe_unavailable(context)
        with self.lock:
            return self._status(self._get(request.job_id, context))

    def GetResult(self, request, context):
        self._maybe_unavailable(context)
        with self.lock:
            return self._result(self._get(request.job_id, context))

    def ListJobs(self, request, context):
        self._maybe_unavailable(context)
        with self.lock:
            out = []
            for job in self.jobs.values():
                self._refresh(job)
                if request.request_id and job["request_id"] != request.request_id:
                    continue
                if request.state and job["state"] != request.state:
                    continue
                out.append(self._status(job))
        return pb.ListJobsResponse(jobs=out)

    def GetBestResult(self, request, context):
        self._maybe_unavailable(context)
        with self.lock:
            jobs = [j for j in self.jobs.values() if j["request_id"] == request.request_id]
            if not jobs:
                context.abort(grpc.StatusCode.NOT_FOUND, f"request_id desconocido: {request.request_id}")
            for j in jobs:
                self._refresh(j)
            done = [j for j in jobs if j["state"] == "DONE"]
            if not done:
                context.abort(grpc.StatusCode.NOT_FOUND, "todavia no hay trabajos DONE en esa peticion")
            if done[0]["model_type"] == "cnn":
                best = max(done, key=lambda j: j["metrics"]["acc_val"])
            else:
                best = min(done, key=lambda j: j["metrics"]["rmse_val"])
            return self._result(best)

    def GetSnapshot(self, request, context):
        self._maybe_unavailable(context)
        with self.lock:
            for job in self.jobs.values():
                self._refresh(job)
            states = [j["state"] for j in self.jobs.values()]
            running = {n: [j["job_id"] for j in self.jobs.values()
                           if j["state"] == "RUNNING" and j["node_id"] == n] for n in FAKE_NODES}
        nodes = [pb.NodeInfo(node_id=n, state="ALIVE", breaker="CLOSED", running_job_ids=running[n])
                 for n in FAKE_NODES]
        return pb.Snapshot(nodes=nodes, pending=states.count("PENDING"), running=states.count("RUNNING"),
                           done=states.count("DONE"), failed=states.count("FAILED"),
                           reassigned=0, duplicates_discarded=0)


def serve(port: int = 50051, unavailable_first: int = 0) -> grpc.Server:
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=8))
    rpc.add_CoordinatorServicer_to_server(FakeCoordinator(unavailable_first), server)
    server.add_insecure_port(f"[::]:{port}")
    server.start()
    return server


def main(argv=None):
    parser = argparse.ArgumentParser(prog="client.fake_server")
    parser.add_argument("--port", type=int, default=50051)
    parser.add_argument("--unavailable-first", type=int, default=0,
                        help="Las primeras N llamadas responden UNAVAILABLE (para probar reintentos)")
    args = parser.parse_args(argv)
    server = serve(args.port, args.unavailable_first)
    print(f"Coordinador FALSO escuchando en localhost:{args.port} (Ctrl+C para detener)", flush=True)
    try:
        server.wait_for_termination()
    except KeyboardInterrupt:
        server.stop(0)


if __name__ == "__main__":
    main()
