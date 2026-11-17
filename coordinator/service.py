import json
import grpc

from coordinator.db import CoordinatorDB
from coordinator.grid import expand_configs
from shared import pipelines_pb2, pipelines_pb2_grpc
from shared.constants import DATA_VERSION, MODEL_TYPES, SEED
from shared.ids import make_job_id, make_request_id


class CoordinatorService(pipelines_pb2_grpc.CoordinatorServicer):
    def __init__(self, db: CoordinatorDB) -> None:
        self.db = db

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

    def GetSnapshot(
        self, request: pipelines_pb2.Empty, context: grpc.ServicerContext
    ) -> pipelines_pb2.Snapshot:
        jobs = self.db.list_jobs()
        return pipelines_pb2.Snapshot(
            pending=sum(1 for j in jobs if j["state"] == "PENDING"),
            running=sum(1 for j in jobs if j["state"] == "RUNNING"),
            done=sum(1 for j in jobs if j["state"] == "DONE"),
            failed=sum(1 for j in jobs if j["state"] == "FAILED"),
            reassigned=self.db.get_counter("reassigned"),
            duplicates_discarded=self.db.get_counter("duplicates_discarded"),
        )
