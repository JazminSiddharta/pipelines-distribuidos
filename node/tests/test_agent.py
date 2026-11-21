"""Pruebas del agente del nodo.

- Unitarias: con un stub falso en memoria (rápidas, sin red).
- Integración: contra node/tests/fake_coordinator.py por gRPC real,
  validando registro, reintentos (UNAVAILABLE), PullJob y ReportResult.

Correr con: python -m pytest node/tests -q
"""

import json
import threading
import time

import grpc
import pytest

from node.agent import NodeAgent
from node.bulkhead import Bulkhead
from node.runner import JobCancelled
from shared import pipelines_pb2 as pb2


# ------------------------------------------------------------------ helpers
@pytest.fixture(autouse=True)
def sin_esperas(monkeypatch):
    """call_with_retry no debe dormir de verdad en las pruebas."""
    monkeypatch.setattr("shared.retry.time.sleep", lambda s: None)


class Unavailable(grpc.RpcError):
    def code(self):
        return grpc.StatusCode.UNAVAILABLE


def esperar(condicion, segundos=5.0):
    limite = time.time() + segundos
    while time.time() < limite:
        if condicion():
            return True
        time.sleep(0.02)
    return False


def runner_ok(job_id, model_type, config, seed, attempt, *, progress_cb=None,
              cancel_event=None, **_):
    for epoch in (1, 2):
        progress_cb(epoch, 2, 0.5)
    return {"metrics": {"rmse_val": 1.5, "train_seconds": 0.1},
            "model_path": f"results/{job_id}/model.joblib",
            "train_seconds": 0.1, "duplicate": False}


class StubFalso:
    """Imita CoordinatorStub con respuestas configurables."""

    def __init__(self, jobs=(), fail_register=0, known=True, cancel=()):
        self.jobs = list(jobs)
        self.fail_register = fail_register
        self.known = known
        self.cancel_ids = list(cancel)
        self.calls = {n: [] for n in ("RegisterNode", "Heartbeat", "PullJob",
                                      "ReportProgress", "ReportResult")}

    def RegisterNode(self, req, timeout=None):
        self.calls["RegisterNode"].append(req)
        if self.fail_register > 0:
            self.fail_register -= 1
            raise Unavailable()
        return pb2.RegisterNodeResponse(ok=True)

    def Heartbeat(self, req, timeout=None):
        self.calls["Heartbeat"].append(req)
        cancel, self.cancel_ids = self.cancel_ids, []
        return pb2.HeartbeatResponse(known=self.known, cancel_job_ids=cancel)

    def PullJob(self, req, timeout=None):
        self.calls["PullJob"].append(req)
        if self.jobs:
            return pb2.PullJobResponse(has_job=True, job=self.jobs.pop(0))
        return pb2.PullJobResponse(has_job=False)

    def ReportProgress(self, req, timeout=None):
        self.calls["ReportProgress"].append(req)
        return pb2.Ack(accepted=True)

    def ReportResult(self, req, timeout=None):
        self.calls["ReportResult"].append(req)
        return pb2.Ack(accepted=True)


def job(job_id="job_1", model_type="lineal", attempt=1):
    return pb2.JobAssignment(job_id=job_id, model_type=model_type,
                             config_json=json.dumps({"alpha": 1.0}), seed=42,
                             data_version="v", timeout_s=60, attempt=attempt)


def agente(stub, tmp_path, **kw):
    kw.setdefault("runner", runner_ok)
    return NodeAgent(stub, node_id="local1", data_dir=str(tmp_path / "data"),
                     results_dir=str(tmp_path / "results"),
                     checkpoint_dir=str(tmp_path / "ckpt"),
                     ready_file=str(tmp_path / "node_ready"), **kw)


def esperar_hilos(a):
    for h in a._threads:
        h.join(timeout=5)


# --------------------------------------------------------------- unitarias
def test_registro_crea_node_ready(tmp_path):
    a = agente(StubFalso(), tmp_path)
    assert not (tmp_path / "node_ready").exists()
    assert a.register()
    assert a.registered.is_set()
    assert (tmp_path / "node_ready").read_text() == "local1"


def test_registro_reintenta_si_coordinador_no_responde(tmp_path):
    stub = StubFalso(fail_register=2)
    a = agente(stub, tmp_path)
    assert a.register()
    assert len(stub.calls["RegisterNode"]) == 3


def test_registro_se_rinde_sin_romper(tmp_path):
    a = agente(StubFalso(fail_register=100), tmp_path)
    assert not a.register()
    assert not (tmp_path / "node_ready").exists()


def test_no_pide_trabajo_sin_registro(tmp_path):
    stub = StubFalso(jobs=[job()])
    assert not agente(stub, tmp_path).pull_once()
    assert stub.calls["PullJob"] == []


def test_pull_manda_lugares_libres_y_reporta_resultado(tmp_path):
    stub = StubFalso(jobs=[job("job_1", "mlp", attempt=2)])
    a = agente(stub, tmp_path)
    a.register()
    assert a.pull_once()
    esperar_hilos(a)

    pedido = stub.calls["PullJob"][0]
    assert (pedido.free_lineal, pedido.free_mlp, pedido.free_cnn) == (4, 2, 1)
    assert [p.epoch for p in stub.calls["ReportProgress"]] == [1, 2]
    res = stub.calls["ReportResult"][0]
    assert res.success and res.job_id == "job_1" and res.attempt == 2
    assert json.loads(res.metrics_json)["rmse_val"] == 1.5
    assert a.bulkhead.running() == {"lineal": 0, "mlp": 0, "cnn": 0}


def test_no_pide_trabajo_si_bulkhead_lleno(tmp_path):
    stub = StubFalso(jobs=[job()])
    b = Bulkhead()
    for _ in range(4):
        b.try_acquire("lineal")
    a = agente(stub, tmp_path, bulkhead=b)
    a.register()
    assert not a.pull_once()
    assert stub.calls["PullJob"] == []


def test_heartbeat_manda_trabajos_en_curso(tmp_path):
    liberar = threading.Event()

    def runner_lento(*args, cancel_event=None, **kw):
        liberar.wait(5)
        return runner_ok(*args, **kw)

    stub = StubFalso(jobs=[job("job_7")])
    a = agente(stub, tmp_path, runner=runner_lento)
    a.register()
    a.pull_once()
    a.heartbeat_once()
    assert list(stub.calls["Heartbeat"][0].running_job_ids) == ["job_7"]
    liberar.set()
    esperar_hilos(a)


def test_known_false_vuelve_a_registrar(tmp_path):
    stub = StubFalso(known=False)
    a = agente(stub, tmp_path)
    a.register()
    a.heartbeat_once()
    assert len(stub.calls["RegisterNode"]) == 2
    assert a.registered.is_set()


def test_cancel_job_ids_aborta_sin_reportar(tmp_path):
    empezo = threading.Event()

    def runner_cancelable(*args, cancel_event=None, **kw):
        empezo.set()
        if cancel_event.wait(5):
            raise JobCancelled()
        return runner_ok(*args, **kw)

    stub = StubFalso(jobs=[job("job_9", "cnn")], cancel=["job_9"])
    a = agente(stub, tmp_path, runner=runner_cancelable)
    a.register()
    a.pull_once()
    assert empezo.wait(2)
    a.heartbeat_once()  # trae cancel_job_ids=["job_9"]
    esperar_hilos(a)
    assert stub.calls["ReportResult"] == []
    assert a.bulkhead.free_slots()["cnn"] == 1


def test_falla_del_pipeline_se_reporta(tmp_path):
    def runner_roto(*args, **kw):
        raise RuntimeError("se acabó la RAM")

    stub = StubFalso(jobs=[job()])
    a = agente(stub, tmp_path, runner=runner_roto)
    a.register()
    a.pull_once()
    esperar_hilos(a)
    res = stub.calls["ReportResult"][0]
    assert not res.success
    assert "se acabó la RAM" in res.error
    assert a.bulkhead.free_slots()["lineal"] == 4


# ------------------------------------------------- integración por gRPC real
def test_contra_coordinador_falso_grpc(tmp_path):
    from node.tests.fake_coordinator import serve
    from shared import pipelines_pb2_grpc as pb2_grpc

    trabajos = [("lineal", {"alpha": a}) for a in (0.1, 1.0, 10.0)]
    trabajos += [("mlp", {"epochs": 2}), ("cnn", {"epochs": 2})]
    server, coord, puerto = serve(0, trabajos, fail_first=2)
    channel = grpc.insecure_channel(f"localhost:{puerto}")
    a = agente(pb2_grpc.CoordinatorStub(channel), tmp_path,
               heartbeat_s=0.1, poll_s=0.05)
    hilo = threading.Thread(target=a.run_forever, daemon=True)
    hilo.start()
    try:
        assert esperar(lambda: len(coord.results) == 5, 15), coord.results.keys()
        assert coord.registrations == ["local1"]
        assert all(r.success for r in coord.results.values())
        assert (tmp_path / "node_ready").exists()

        # el coordinador "se reinicia": el nodo debe volver a registrarse
        coord.forget_node()
        assert esperar(lambda: len(coord.registrations) == 2, 5)
    finally:
        a.stop()
        hilo.join(timeout=5)
        channel.close()
        server.stop(0)
    assert not (tmp_path / "node_ready").exists()


def test_resultado_tardio_se_reporta_igual(tmp_path):
    """T5: el nodo lento reporta su resultado aunque lo hayan reasignado;
    el coordinador es quien lo descarta (duplicates_discarded)."""
    def runner_tardio(*args, **kw):
        r = runner_ok(*args, **kw)
        r["late"] = True
        return r

    stub = StubFalso(jobs=[job("job_lento")])
    a = agente(stub, tmp_path, runner=runner_tardio)
    a.register()
    a.pull_once()
    esperar_hilos(a)
    assert [r.job_id for r in stub.calls["ReportResult"]] == ["job_lento"]
    assert a.bulkhead.free_slots()["lineal"] == 4


def test_dos_intentos_del_mismo_trabajo_no_se_pisan(tmp_path):
    """Visto por Ángeles: intento 2 y 3 del mismo job_id en el mismo nodo.
    Al llegar el intento 3 se cancela el 2; el 3 sigue y se reporta."""
    liberar = threading.Event()
    cancelados = []

    def runner_bloqueado(job_id, model_type, config, seed, attempt, *, cancel_event=None, **kw):
        if cancel_event.wait(5) and not liberar.is_set():
            cancelados.append(attempt)
            raise JobCancelled()
        return runner_ok(job_id, model_type, config, seed, attempt, **kw)

    stub = StubFalso(jobs=[job("job_x", attempt=2), job("job_x", attempt=3)])
    a = agente(stub, tmp_path, runner=runner_bloqueado)
    a.register()
    assert a.pull_once()            # intento 2
    assert a.pull_once()            # intento 3 -> cancela el 2
    assert esperar(lambda: cancelados == [2], 3)
    assert a.running_job_ids() == ["job_x"]  # el heartbeat lo manda una sola vez
    liberar.set()
    with a._lock:
        evento3 = a._running[("job_x", 3)]
    evento3.set()  # deja terminar al intento 3
    esperar_hilos(a)
    assert [(r.job_id, r.attempt) for r in stub.calls["ReportResult"]] == [("job_x", 3)]
    assert a.bulkhead.free_slots()["lineal"] == 4
