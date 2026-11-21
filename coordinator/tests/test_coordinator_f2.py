from concurrent import futures
import json
import time
import grpc
import pytest

from coordinator.db import CoordinatorDB
from coordinator.service import CoordinatorService
from shared import pipelines_pb2, pipelines_pb2_grpc


@pytest.fixture()
def grpc_f2_env(tmp_path):
    db_path = str(tmp_path / "coord_f2.db")
    db = CoordinatorDB(db_path=db_path)
    service = CoordinatorService(db)
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=8))
    pipelines_pb2_grpc.add_CoordinatorServicer_to_server(service, server)
    port = server.add_insecure_port("127.0.0.1:0")
    server.start()

    channel = grpc.insecure_channel(f"127.0.0.1:{port}")
    stub = pipelines_pb2_grpc.CoordinatorStub(channel)

    yield stub, service, db

    service.shutdown()
    channel.close()
    server.stop(grace=1).wait()
    db.close()


def test_worker_lifecycle_and_bulkhead(grpc_f2_env):
    stub, _, _ = grpc_f2_env

    reg = stub.RegisterNode(pipelines_pb2.RegisterNodeRequest(node_id="node-1"))
    assert reg.ok is True

    sub = stub.SubmitRequest(
        pipelines_pb2.SubmitRequestMsg(
            model_type="cnn",
            base_config_json=json.dumps({"lr": 0.001, "epochs": 2}),
            grid_search=False,
            seed=42,
        )
    )
    job_id = sub.job_ids[0]

    # Si free_cnn=0, no debe asignar el trabajo CNN
    no_pull = stub.PullJob(
        pipelines_pb2.PullJobRequest(
            node_id="node-1", free_lineal=4, free_mlp=2, free_cnn=0
        )
    )
    assert no_pull.has_job is False

    # Con free_cnn=1 si lo asigna
    pulled = stub.PullJob(
        pipelines_pb2.PullJobRequest(
            node_id="node-1", free_lineal=4, free_mlp=2, free_cnn=1
        )
    )
    assert pulled.has_job is True
    assert pulled.job.job_id == job_id
    assert pulled.job.attempt == 1

    ack_prog = stub.ReportProgress(
        pipelines_pb2.ProgressReport(
            node_id="node-1", job_id=job_id, epoch=1, total_epochs=2, loss=0.45
        )
    )
    assert ack_prog.accepted is True

    ack_res = stub.ReportResult(
        pipelines_pb2.ResultReport(
            node_id="node-1",
            job_id=job_id,
            attempt=1,
            success=True,
            metrics_json=json.dumps({"acc_val": 0.88}),
            model_path="artifacts/cnn.pt",
            train_seconds=3.4,
        )
    )
    assert ack_res.accepted is True

    status = stub.GetJobStatus(pipelines_pb2.JobRef(job_id=job_id))
    assert status.state == "DONE"
    assert status.epoch == 1


def test_node_down_reassignment_and_stale_result_discarded(grpc_f2_env):
    stub, service, db = grpc_f2_env

    stub.RegisterNode(pipelines_pb2.RegisterNodeRequest(node_id="node-1"))
    stub.RegisterNode(pipelines_pb2.RegisterNodeRequest(node_id="node-2"))

    sub = stub.SubmitRequest(
        pipelines_pb2.SubmitRequestMsg(
            model_type="lineal",
            base_config_json=json.dumps({"alpha": 1.0}),
            grid_search=False,
            seed=42,
        )
    )
    job_id = sub.job_ids[0]

    # node-1 toma el trabajo (attempt=1)
    p1 = stub.PullJob(
        pipelines_pb2.PullJobRequest(
            node_id="node-1", free_lineal=4, free_mlp=2, free_cnn=1
        )
    )
    assert p1.has_job is True
    assert p1.job.attempt == 1

    # Simulamos que node-1 dejo de mandar heartbeat hace 10 segundos (> 6 s)
    with db._lock, db._conn:
        db._conn.execute(
            "UPDATE nodes SET last_heartbeat = ? WHERE node_id = 'node-1'",
            (time.time() - 10.0,),
        )

    events = service.run_watchdog_tick()
    ev_types = [e["type"] for e in events]
    assert "NODE_DOWN" in ev_types
    assert "JOB_REASSIGNED" in ev_types

    # node-2 toma el trabajo reasignado (attempt=2)
    p2 = stub.PullJob(
        pipelines_pb2.PullJobRequest(
            node_id="node-2", free_lineal=4, free_mlp=2, free_cnn=1
        )
    )
    assert p2.has_job is True
    assert p2.job.job_id == job_id
    assert p2.job.attempt == 2

    # Si node-1 despierta y manda heartbeat, se le ordena cancelar job_id
    hb = stub.Heartbeat(
        pipelines_pb2.HeartbeatRequest(
            node_id="node-1", running_job_ids=[job_id]
        )
    )
    assert job_id in hb.cancel_job_ids

    # Si node-1 intenta reportar el resultado viejo (attempt=1), se descarta
    late = stub.ReportResult(
        pipelines_pb2.ResultReport(
            node_id="node-1",
            job_id=job_id,
            attempt=1,
            success=True,
            metrics_json=json.dumps({"rmse_val": 9.9}),
            model_path="late.pt",
            train_seconds=5.0,
        )
    )
    assert late.accepted is False

    snap = stub.GetSnapshot(pipelines_pb2.Empty())
    assert snap.reassigned == 1
    assert snap.duplicates_discarded == 1


def test_circuit_breaker_opens_after_three_failures(grpc_f2_env):
    stub, _, _ = grpc_f2_env

    stub.RegisterNode(pipelines_pb2.RegisterNodeRequest(node_id="node-flaky"))
    stub.RegisterNode(pipelines_pb2.RegisterNodeRequest(node_id="node-healthy"))

    sub = stub.SubmitRequest(
        pipelines_pb2.SubmitRequestMsg(
            model_type="mlp",
            base_config_json=json.dumps({"hidden": 64}),
            grid_search=True,
            grid_json=json.dumps({"lr": [0.1, 0.01, 0.001]}),
            seed=42,
        )
    )
    assert len(sub.job_ids) == 3

    # node-flaky falla 3 trabajos seguidos -> abre el Circuit Breaker
    for _ in range(3):
        pulled = stub.PullJob(
            pipelines_pb2.PullJobRequest(
                node_id="node-flaky", free_lineal=4, free_mlp=2, free_cnn=1
            )
        )
        assert pulled.has_job is True
        stub.ReportResult(
            pipelines_pb2.ResultReport(
                node_id="node-flaky",
                job_id=pulled.job.job_id,
                attempt=pulled.job.attempt,
                success=False,
                error="fallo simulado",
            )
        )

    # Con el circuito OPEN, node-flaky ya no recibe mas trabajos
    blocked = stub.PullJob(
        pipelines_pb2.PullJobRequest(
            node_id="node-flaky", free_lineal=4, free_mlp=2, free_cnn=1
        )
    )
    assert blocked.has_job is False

    snap = stub.GetSnapshot(pipelines_pb2.Empty())
    flaky_info = next(n for n in snap.nodes if n.node_id == "node-flaky")
    assert flaky_info.breaker == "OPEN"
    assert flaky_info.state == "DEGRADED"

    # node-healthy si puede tomar los trabajos reencolados
    rescued = stub.PullJob(
        pipelines_pb2.PullJobRequest(
            node_id="node-healthy", free_lineal=4, free_mlp=2, free_cnn=1
        )
    )
    assert rescued.has_job is True
    assert rescued.job.attempt == 2


def test_timeout_scale_reassignment_and_late_result_discarded(grpc_f2_env, monkeypatch):
    stub, service, db = grpc_f2_env
    monkeypatch.setenv("TIMEOUT_SCALE", "0.05")  # lineal: 60s * 0.05 = 3.0s

    stub.RegisterNode(pipelines_pb2.RegisterNodeRequest(node_id="node-slow"))
    stub.RegisterNode(pipelines_pb2.RegisterNodeRequest(node_id="node-fast"))

    sub = stub.SubmitRequest(
        pipelines_pb2.SubmitRequestMsg(
            model_type="lineal",
            base_config_json=json.dumps({"alpha": 0.5}),
            grid_search=False,
            seed=42,
        )
    )
    job_id = sub.job_ids[0]

    p1 = stub.PullJob(
        pipelines_pb2.PullJobRequest(
            node_id="node-slow", free_lineal=4, free_mlp=2, free_cnn=1
        )
    )
    assert p1.has_job is True
    assert p1.job.timeout_s == 9
    assert p1.job.attempt == 1

    # Simulamos 10 s transcurridos (> 9.0 s escalado, pero < 180 s sin escalar)
    with db._lock, db._conn:
        db._conn.execute(
            "UPDATE jobs SET assigned_at = ? WHERE job_id = ?",
            (time.time() - 10.0, job_id),
        )

    events = service.run_watchdog_tick()
    assert any(e["type"] == "JOB_REASSIGNED" and e["job_id"] == job_id for e in events)

    p2 = stub.PullJob(
        pipelines_pb2.PullJobRequest(
            node_id="node-fast", free_lineal=4, free_mlp=2, free_cnn=1
        )
    )
    assert p2.has_job is True
    assert p2.job.attempt == 2

    # node-slow termina tarde y reporta attempt=1 -> coordinador lo descarta
    late = stub.ReportResult(
        pipelines_pb2.ResultReport(
            node_id="node-slow",
            job_id=job_id,
            attempt=1,
            success=True,
            metrics_json=json.dumps({"rmse_val": 5.0}),
            model_path="slow.joblib",
            train_seconds=4.1,
        )
    )
    assert late.accepted is False

    # node-fast entrega attempt=2 -> guardado como DONE
    ok = stub.ReportResult(
        pipelines_pb2.ResultReport(
            node_id="node-fast",
            job_id=job_id,
            attempt=2,
            success=True,
            metrics_json=json.dumps({"rmse_val": 2.1}),
            model_path="fast.joblib",
            train_seconds=1.2,
        )
    )
    assert ok.accepted is True

    snap = stub.GetSnapshot(pipelines_pb2.Empty())
    assert snap.reassigned == 1
    assert snap.duplicates_discarded == 1
    assert snap.done == 1
