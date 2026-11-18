"""Pruebas del CLI contra el coordinador falso.

Correr desde la raiz del repo:  python -m pytest client/tests -q
"""
import json
import socket

import pytest

from client import cli
from client.fake_server import serve

LINEAL_GRID = "shared/examples/request_lineal_grid.json"


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture()
def server():
    port = _free_port()
    srv = serve(port)
    yield f"localhost:{port}"
    srv.stop(0)


def run(capsys, *args):
    code = cli.main(list(args))
    out = capsys.readouterr().out
    return code, out


def test_submit_wait_best_y_repetido(server, capsys):
    code, out = run(capsys, "--addr", server, "submit", "--file", LINEAL_GRID)
    assert code == 0
    sub = json.loads(out)
    assert sub["request_id"].startswith("req_") and sub["total"] == 8 and sub["already_existing"] == 0

    code, out = run(capsys, "--addr", server, "wait", "--request-id", sub["request_id"], "--interval", "0.5")
    assert code == 0 and json.loads(out)["summary"] == "8 DONE, 0 FAILED"

    code, out = run(capsys, "--addr", server, "best", "--request-id", sub["request_id"])
    best = json.loads(out)
    assert code == 0 and "rmse_val" in best["metrics"] and "regularizer" in best["config"]

    # Enviar lo mismo otra vez no crea trabajos nuevos.
    code, out = run(capsys, "--addr", server, "submit", "--file", LINEAL_GRID)
    assert json.loads(out)["already_existing"] == 8

    code, out = run(capsys, "--addr", server, "summary")
    assert json.loads(out)["done"] == 8


def test_job_desconocido_da_not_found(server, capsys):
    code, out = run(capsys, "--addr", server, "status", "--job-id", "job_0000000000000000")
    assert code == 1 and json.loads(out)["error"] == "NOT_FOUND"


def test_modelo_invalido_da_invalid_argument(server, capsys, tmp_path):
    bad = tmp_path / "svm.json"
    bad.write_text(json.dumps({"model_type": "svm", "base_config": {}, "seed": 42}))
    code, out = run(capsys, "--addr", server, "submit", "--file", str(bad))
    assert code == 1 and json.loads(out)["error"] == "INVALID_ARGUMENT"


def test_sin_coordinador_mensaje_claro(capsys, monkeypatch):
    monkeypatch.setattr(cli, "RPC_DEADLINE_S", 0.3)
    monkeypatch.setattr(cli.time, "sleep", lambda s: None)  # sin esperar los reintentos
    addr = f"localhost:{_free_port()}"
    code, out = run(capsys, "--addr", addr, "summary")
    assert code == 1 and "No pude conectar al coordinador" in out
