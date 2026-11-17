from concurrent import futures
import json
from pathlib import Path

import grpc
import pytest

from coordinator.db import CoordinatorDB
from coordinator.service import CoordinatorService
from shared import pipelines_pb2, pipelines_pb2_grpc


@pytest.fixture()
def grpc_env(tmp_path):
    db_file = tmp_path / "test_coordinator.db"
    db = CoordinatorDB(str(db_file))
    service = CoordinatorService(db)

    server = grpc.server(futures.ThreadPoolExecutor(max_workers=4))
    pipelines_pb2_grpc.add_CoordinatorServicer_to_server(service, server)
    port = server.add_insecure_port("127.0.0.1:0")
    server.start()

    channel = grpc.insecure_channel(f"127.0.0.1:{port}")
    stub = pipelines_pb2_grpc.CoordinatorStub(channel)

    yield stub, db

    channel.close()
    server.stop(grace=0).wait()
    db.close()


def test_reference_set_expands_34_jobs_and_idempotency(grpc_env):
    stub, _ = grpc_env
    ref = json.loads(Path("shared/reference_set.json").read_text(encoding="utf-8"))
    seed = int(ref["seed"])

    expected_counts = {"lineal": 8, "mlp": 18, "cnn": 8}
    responses = {}

    for model_type, expected in expected_counts.items():
        spec = ref[model_type]
        resp = stub.SubmitRequest(
            pipelines_pb2.SubmitRequestMsg(
                model_type=model_type,
                base_config_json=json.dumps(spec["base_config"]),
                grid_search=True,
                grid_json=json.dumps(spec["grid"]),
                seed=seed,
                experiment_id="REF",
            )
        )
        assert len(resp.job_ids) == expected
        assert resp.already_existing == 0
        responses[model_type] = resp

    all_jobs = stub.ListJobs(pipelines_pb2.ListJobsRequest()).jobs
    assert len(all_jobs) == 34

    # Reenviar lineal debe detectar los 8 ya existentes sin duplicar
    spec_lin = ref["lineal"]
    dup_resp = stub.SubmitRequest(
        pipelines_pb2.SubmitRequestMsg(
            model_type="lineal",
            base_config_json=json.dumps(spec_lin["base_config"]),
            grid_search=True,
            grid_json=json.dumps(spec_lin["grid"]),
            seed=seed,
            experiment_id="REF",
        )
    )
    assert dup_resp.request_id == responses["lineal"].request_id
    assert list(dup_resp.job_ids) == list(responses["lineal"].job_ids)
    assert dup_resp.already_existing == 8
    assert len(stub.ListJobs(pipelines_pb2.ListJobsRequest()).jobs) == 34


def test_unsupported_model_returns_invalid_argument(grpc_env):
    stub, _ = grpc_env
    with pytest.raises(grpc.RpcError) as exc_info:
        stub.SubmitRequest(
            pipelines_pb2.SubmitRequestMsg(
                model_type="svm",
                base_config_json='{"c": 1.0}',
                grid_search=False,
                seed=42,
            )
        )
    assert exc_info.value.code() == grpc.StatusCode.INVALID_ARGUMENT


def test_status_best_result_and_startup_recovery(grpc_env):
    stub, db = grpc_env
    resp = stub.SubmitRequest(
        pipelines_pb2.SubmitRequestMsg(
            model_type="lineal",
            base_config_json='{"regularizer": "ridge"}',
            grid_search=True,
            grid_json='{"alpha": [0.1, 1.0]}',
            seed=42,
        )
    )
    assert len(resp.job_ids) == 2
    j1, j2 = resp.job_ids

    status = stub.GetJobStatus(pipelines_pb2.JobRef(job_id=j1))
    assert status.state == "PENDING"
    assert status.model_type == "lineal"

    with pytest.raises(grpc.RpcError) as exc_info:
        stub.GetJobStatus(pipelines_pb2.JobRef(job_id="job_no_existe"))
    assert exc_info.value.code() == grpc.StatusCode.NOT_FOUND

    # Simular que ambos terminan para probar GetBestResult (menor rmse_val)
    with db._lock, db._conn:
        db._conn.execute(
            "UPDATE jobs SET state='DONE', metrics_json=? WHERE job_id=?",
            ('{"rmse_val": 4.80, "r2_val": 0.55}', j1),
        )
        db._conn.execute(
            "UPDATE jobs SET state='DONE', metrics_json=? WHERE job_id=?",
            ('{"rmse_val": 3.95, "r2_val": 0.67}', j2),
        )

    best = stub.GetBestResult(pipelines_pb2.RequestRef(request_id=resp.request_id))
    assert best.job_id == j2

    # Probar recuperacion de trabajos RUNNING al reiniciar
    with db._lock, db._conn:
        db._conn.execute("UPDATE jobs SET state='RUNNING' WHERE job_id=?", (j1,))
    recovered = db.recover_on_startup()
    assert recovered == 1
    assert db.get_job(j1)["state"] == "PENDING"
