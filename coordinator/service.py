import json
import queue
import threading
import time
import grpc

from coordinator.db import CoordinatorDB
from coordinator.grid import expand_configs
from shared import pipelines_pb2, pipelines_pb2_grpc
from shared.constants import DATA_VERSION, MODEL_TYPES, SEED
from shared.ids import make_job_id, make_request_id


class CoordinatorService(pipelines_pb2_grpc.CoordinatorServicer):
    def __init__(self, db: CoordinatorDB) -> None:
        self.db = db
        self._sub_lock = threading.Lock()
        self._subscribers: list[queue.Queue[pipelines_pb2.Event]] = []
        self._stop_event = threading.Event()

    def shutdown(self) -> None:
        self._stop_event.set()

    def _publish_event(
        self,
        event_type: str,
        node_id: str = "",
        job_id: str = "",
        payload: dict | None = None,
    ) -> None:
        ev = pipelines_pb2.Event(
            ts_ms=int(time.time() * 1000),
            type=event_type,
            node_id=node_id,
            job_id=job_id,
            payload_json=json.dumps(payload or {}),
        )
        with self._sub_lock:
            for q in list(self._subscribers):
                try:
                    q.put_nowait(ev)
                except queue.Full:
                    pass

    def run_watchdog_tick(self) -> list[dict]:
        events = self.db.sweep_timeouts_and_nodes()
        for ev in events:
            self._publish_event(
                event_type=ev["type"],
                node_id=ev.get("node_id", ""),
                job_id=ev.get("job_id", ""),
            )
        return events

    @staticmethod
    def _to_job_status(job: dict) -> pipelines_pb2.JobStatus:
        return pipelines_pb2.JobStatus(
            job_id=job["job_id"],
            state=job["state"],
            model_type=job["model_type"],
            config_json=job["config_json"],
            attempts=int(job["attempts"]),
            node_id=job["node_id"],
            epoch=int(job["epoch"]),
            total_epochs=int(job["total_epochs"]),
            last_loss=float(job["last_loss"]),
            request_id=job["request_id"],
            experiment_id=job["experiment_id"],
        )

    # --- Endpoints de Usuario / CLI ---

    def SubmitRequest(
        self, request: pipelines_pb2.SubmitRequestMsg, context: grpc.ServicerContext
    ) -> pipelines_pb2.SubmitResponse:
        if request.model_type not in MODEL_TYPES:
            context.abort(
                grpc.StatusCode.INVALID_ARGUMENT,
                f"Modelo no soportado: '{request.model_type}'. Permitidos: {MODEL_TYPES}",
            )

        try:
            base_config = json.loads(request.base_config_json) if request.base_config_json else {}
            grid = json.loads(request.grid_json) if request.grid_json else {}
        except json.JSONDecodeError as exc:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, f"JSON invalido: {exc}")

        if not isinstance(base_config, dict) or not isinstance(grid, dict):
            context.abort(
                grpc.StatusCode.INVALID_ARGUMENT,
                "base_config_json y grid_json deben ser objetos JSON",
            )

        seed = int(request.seed) if request.seed != 0 else SEED
        configs = expand_configs(base_config, request.grid_search, grid)

        jobs_spec: list[tuple[str, dict]] = []
        for cfg in configs:
            job_id = make_job_id(request.model_type, cfg, DATA_VERSION, seed)
            jobs_spec.append((job_id, cfg))

        request_id = make_request_id([jid for jid, _ in jobs_spec])
        job_ids, already_existing = self.db.submit_jobs(
            request_id=request_id,
            experiment_id=request.experiment_id,
            model_type=request.model_type,
            seed=seed,
            data_version=DATA_VERSION,
            jobs_spec=jobs_spec,
        )

        self._publish_event(
            "REQUEST_SUBMITTED",
            payload={
                "request_id": request_id,
                "model_type": request.model_type,
                "total_jobs": len(job_ids),
                "already_existing": already_existing,
            },
        )

        return pipelines_pb2.SubmitResponse(
            request_id=request_id,
            job_ids=job_ids,
            already_existing=already_existing,
        )

    def GetJobStatus(
        self, request: pipelines_pb2.JobRef, context: grpc.ServicerContext
    ) -> pipelines_pb2.JobStatus:
        job = self.db.get_job(request.job_id)
        if job is None:
            context.abort(grpc.StatusCode.NOT_FOUND, f"job_id no encontrado: {request.job_id}")
        return self._to_job_status(job)

    def GetResult(
        self, request: pipelines_pb2.JobRef, context: grpc.ServicerContext
    ) -> pipelines_pb2.JobResult:
        job = self.db.get_job(request.job_id)
        if job is None:
            context.abort(grpc.StatusCode.NOT_FOUND, f"job_id no encontrado: {request.job_id}")
        return pipelines_pb2.JobResult(
            job_id=job["job_id"],
            state=job["state"],
            metrics_json=job["metrics_json"],
            model_path=job["model_path"],
            train_seconds=float(job["train_seconds"]),
            node_id=job["node_id"],
        )

    def ListJobs(
        self, request: pipelines_pb2.ListJobsRequest, context: grpc.ServicerContext
    ) -> pipelines_pb2.ListJobsResponse:
        jobs = self.db.list_jobs(request_id=request.request_id, state=request.state)
        return pipelines_pb2.ListJobsResponse(
            jobs=[self._to_job_status(j) for j in jobs]
        )

    def GetBestResult(
        self, request: pipelines_pb2.RequestRef, context: grpc.ServicerContext
    ) -> pipelines_pb2.JobResult:
        all_jobs = self.db.list_jobs(request_id=request.request_id)
        if not all_jobs:
            context.abort(
                grpc.StatusCode.NOT_FOUND,
                f"request_id no encontrado: {request.request_id}",
            )
        best = self.db.get_best_result(request.request_id)
        if best is None:
            context.abort(
                grpc.StatusCode.NOT_FOUND,
                f"No hay trabajos DONE para request_id: {request.request_id}",
            )
        return pipelines_pb2.JobResult(
            job_id=best["job_id"],
            state=best["state"],
            metrics_json=best["metrics_json"],
            model_path=best["model_path"],
            train_seconds=float(best["train_seconds"]),
            node_id=best["node_id"],
        )

    # --- Endpoints de Observabilidad / Dashboard ---

    def GetSnapshot(
        self, request: pipelines_pb2.Empty, context: grpc.ServicerContext
    ) -> pipelines_pb2.Snapshot:
        snap = self.db.get_snapshot_data()
        nodes_msg = [
            pipelines_pb2.NodeInfo(
                node_id=n["node_id"],
                state=n["state"],
                breaker=n["breaker"],
                running_job_ids=n["running_job_ids"],
            )
            for n in snap["nodes"]
        ]
        return pipelines_pb2.Snapshot(
            nodes=nodes_msg,
            pending=snap["pending"],
            running=snap["running"],
            done=snap["done"],
            failed=snap["failed"],
            reassigned=snap["reassigned"],
            duplicates_discarded=snap["duplicates_discarded"],
        )

    def StreamEvents(
        self, request: pipelines_pb2.Empty, context: grpc.ServicerContext
    ):
        q: queue.Queue[pipelines_pb2.Event] = queue.Queue(maxsize=256)
        with self._sub_lock:
            self._subscribers.append(q)
        try:
            while context.is_active() and not self._stop_event.is_set():
                try:
                    ev = q.get(timeout=0.5)
                    yield ev
                except queue.Empty:
                    continue
        finally:
            with self._sub_lock:
                if q in self._subscribers:
                    self._subscribers.remove(q)

    # --- Endpoints de Workers (Nodos) ---

    def RegisterNode(
        self, request: pipelines_pb2.RegisterNodeRequest, context: grpc.ServicerContext
    ) -> pipelines_pb2.RegisterNodeResponse:
        if not request.node_id:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, "node_id requerido")
        ok = self.db.register_node(request.node_id)
        self._publish_event("NODE_REGISTERED", node_id=request.node_id)
        return pipelines_pb2.RegisterNodeResponse(ok=ok)

    def Heartbeat(
        self, request: pipelines_pb2.HeartbeatRequest, context: grpc.ServicerContext
    ) -> pipelines_pb2.HeartbeatResponse:
        known, cancel_ids = self.db.record_heartbeat(
            request.node_id, list(request.running_job_ids)
        )
        return pipelines_pb2.HeartbeatResponse(
            known=known,
            cancel_job_ids=cancel_ids,
        )

    def PullJob(
        self, request: pipelines_pb2.PullJobRequest, context: grpc.ServicerContext
    ) -> pipelines_pb2.PullJobResponse:
        job = self.db.pull_job(
            node_id=request.node_id,
            free_lineal=int(request.free_lineal),
            free_mlp=int(request.free_mlp),
            free_cnn=int(request.free_cnn),
        )
        if job is None:
            return pipelines_pb2.PullJobResponse(has_job=False)

        self._publish_event(
            "JOB_ASSIGNED",
            node_id=request.node_id,
            job_id=job["job_id"],
            payload={"model_type": job["model_type"], "attempt": int(job["attempts"])},
        )
        return pipelines_pb2.PullJobResponse(
            has_job=True,
            job=pipelines_pb2.JobAssignment(
                job_id=job["job_id"],
                model_type=job["model_type"],
                config_json=job["config_json"],
                seed=int(job["seed"]),
                data_version=job["data_version"],
                timeout_s=int(job["timeout_s"]),
                attempt=int(job["attempts"]),
            ),
        )

    def ReportProgress(
        self, request: pipelines_pb2.ProgressReport, context: grpc.ServicerContext
    ) -> pipelines_pb2.Ack:
        accepted, detail = self.db.report_progress(
            node_id=request.node_id,
            job_id=request.job_id,
            epoch=int(request.epoch),
            total_epochs=int(request.total_epochs),
            loss=float(request.loss),
        )
        if accepted:
            self._publish_event(
                "JOB_PROGRESS",
                node_id=request.node_id,
                job_id=request.job_id,
                payload={
                    "epoch": int(request.epoch),
                    "total_epochs": int(request.total_epochs),
                    "loss": float(request.loss),
                },
            )
        return pipelines_pb2.Ack(accepted=accepted, detail=detail)

    def ReportResult(
        self, request: pipelines_pb2.ResultReport, context: grpc.ServicerContext
    ) -> pipelines_pb2.Ack:
        accepted, detail, event_type = self.db.report_result(
            node_id=request.node_id,
            job_id=request.job_id,
            attempt=int(request.attempt),
            success=bool(request.success),
            metrics_json=request.metrics_json,
            model_path=request.model_path,
            train_seconds=float(request.train_seconds),
            error=request.error,
        )
        if event_type:
            self._publish_event(
                event_type,
                node_id=request.node_id,
                job_id=request.job_id,
                payload={"detail": detail},
            )
        return pipelines_pb2.Ack(accepted=accepted, detail=detail)
