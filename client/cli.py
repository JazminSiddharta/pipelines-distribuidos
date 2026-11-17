"""CLI del sistema de pipelines distribuidos.

Uso (desde la raiz del repo, con el entorno activo):
    python -m client.cli submit --file shared/examples/request_lineal_grid.json
    python -m client.cli status --job-id job_xxx
    python -m client.cli result --job-id job_xxx
    python -m client.cli list [--request-id req_xxx] [--state DONE]
    python -m client.cli best --request-id req_xxx
    python -m client.cli wait --request-id req_xxx
    python -m client.cli summary

Direccion del coordinador: --addr, o la variable COORDINATOR_ADDR (.env),
o localhost:50051. Todas las salidas son JSON.
"""
import argparse
import json
import os
import random
import sys
import time

import grpc
from dotenv import load_dotenv

from shared import pipelines_pb2 as pb, pipelines_pb2_grpc as rpc
from shared.constants import RETRY_BASE_S, RETRY_CAP_S, RETRY_FACTOR, RETRY_MAX, RPC_DEADLINE_S

try:
    from shared.retry import call_with_retry  # version oficial (Enrique)
except ImportError:
    # Reintento temporal con la misma firma, mientras shared/retry.py llega a main.
    _RETRYABLE = (grpc.StatusCode.UNAVAILABLE, grpc.StatusCode.DEADLINE_EXCEEDED)

    def call_with_retry(fn):
        for intento in range(RETRY_MAX):
            try:
                return fn()
            except grpc.RpcError as e:
                if e.code() not in _RETRYABLE or intento == RETRY_MAX - 1:
                    raise
                time.sleep(random.uniform(0, min(RETRY_CAP_S, RETRY_BASE_S * RETRY_FACTOR ** intento)))

ACTIVE_STATES = ("PENDING", "RUNNING")


class ConnectionFailed(Exception):
    pass


# ---------------------------------------------------------------------------
# Conversion de mensajes a dict
# ---------------------------------------------------------------------------
def _loads(text: str):
    if not text:
        return {}
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def job_status_to_dict(j) -> dict:
    return {"job_id": j.job_id, "state": j.state, "model_type": j.model_type,
            "config": _loads(j.config_json), "attempts": j.attempts, "node_id": j.node_id,
            "epoch": j.epoch, "total_epochs": j.total_epochs, "last_loss": j.last_loss,
            "request_id": j.request_id, "experiment_id": j.experiment_id}


def job_result_to_dict(r) -> dict:
    return {"job_id": r.job_id, "state": r.state, "metrics": _loads(r.metrics_json),
            "model_path": r.model_path, "train_seconds": r.train_seconds, "node_id": r.node_id}


def load_request_file(path: str) -> pb.SubmitRequestMsg:
    # utf-8-sig acepta archivos guardados en Windows con BOM.
    with open(path, encoding="utf-8-sig") as f:
        req = json.load(f)
    return pb.SubmitRequestMsg(
        model_type=req["model_type"],
        base_config_json=json.dumps(req.get("base_config", {})),
        grid_search=bool(req.get("grid_search", False)),
        grid_json=json.dumps(req.get("grid", {})),
        seed=int(req.get("seed", 42)),
        experiment_id=req.get("experiment_id", ""),
    )


# ---------------------------------------------------------------------------
# Comandos
# ---------------------------------------------------------------------------
class Client:
    def __init__(self, addr: str):
        self.addr = addr
        self.channel = grpc.insecure_channel(addr)
        self.stub = rpc.CoordinatorStub(self.channel)

    def call(self, method: str, request):
        fn = getattr(self.stub, method)
        try:
            return call_with_retry(lambda: fn(request, timeout=RPC_DEADLINE_S))
        except grpc.RpcError as e:
            if e.code() in (grpc.StatusCode.UNAVAILABLE, grpc.StatusCode.DEADLINE_EXCEEDED):
                raise ConnectionFailed() from e
            raise

    def submit(self, args):
        r = self.call("SubmitRequest", load_request_file(args.file))
        return {"request_id": r.request_id, "job_ids": list(r.job_ids),
                "total": len(r.job_ids), "already_existing": r.already_existing}

    def status(self, args):
        return job_status_to_dict(self.call("GetJobStatus", pb.JobRef(job_id=args.job_id)))

    def result(self, args):
        return job_result_to_dict(self.call("GetResult", pb.JobRef(job_id=args.job_id)))

    def list(self, args):
        r = self.call("ListJobs", pb.ListJobsRequest(request_id=args.request_id, state=args.state))
        jobs = [job_status_to_dict(j) for j in r.jobs]
        return {"count": len(jobs), "jobs": jobs}

    def best(self, args):
        r = self.call("GetBestResult", pb.RequestRef(request_id=args.request_id))
        out = job_result_to_dict(r)
        status = self.call("GetJobStatus", pb.JobRef(job_id=r.job_id))
        out["config"] = _loads(status.config_json)
        return out

    def wait(self, args):
        start = time.time()
        while True:
            r = self.call("ListJobs", pb.ListJobsRequest(request_id=args.request_id))
            states = [j.state for j in r.jobs]
            done, failed = states.count("DONE"), states.count("FAILED")
            active = sum(states.count(s) for s in ACTIVE_STATES)
            print(f"  ... {done} DONE, {failed} FAILED, {active} en curso", file=sys.stderr, flush=True)
            if not states:
                return {"request_id": args.request_id, "error": "request_id sin trabajos"}
            if active == 0:
                return {"request_id": args.request_id, "total": len(states), "done": done,
                        "failed": failed, "summary": f"{done} DONE, {failed} FAILED",
                        "seconds": round(time.time() - start, 1)}
            if args.timeout and time.time() - start > args.timeout:
                return {"request_id": args.request_id, "timeout": True, "done": done,
                        "failed": failed, "active": active}
            time.sleep(args.interval)

    def summary(self, args):
        s = self.call("GetSnapshot", pb.Empty())
        return {"pending": s.pending, "running": s.running, "done": s.done, "failed": s.failed,
                "reassigned": s.reassigned, "duplicates_discarded": s.duplicates_discarded,
                "nodes": [{"node_id": n.node_id, "state": n.state, "breaker": n.breaker,
                           "running_job_ids": list(n.running_job_ids)} for n in s.nodes]}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="client.cli", description="Cliente del coordinador de pipelines")
    parser.add_argument("--addr", default=None,
                        help="Direccion del coordinador (por defecto COORDINATOR_ADDR o localhost:50051)")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("submit", help="Envia una peticion desde un archivo JSON")
    p.add_argument("--file", required=True)

    p = sub.add_parser("status", help="Estado de un trabajo")
    p.add_argument("--job-id", required=True)

    p = sub.add_parser("result", help="Metricas y ruta del modelo de un trabajo")
    p.add_argument("--job-id", required=True)

    p = sub.add_parser("list", help="Lista trabajos")
    p.add_argument("--request-id", default="")
    p.add_argument("--state", default="")

    p = sub.add_parser("best", help="Mejor resultado de un grid")
    p.add_argument("--request-id", required=True)

    p = sub.add_parser("wait", help="Espera a que termine una peticion")
    p.add_argument("--request-id", required=True)
    p.add_argument("--interval", type=float, default=1.0, help="Segundos entre consultas")
    p.add_argument("--timeout", type=float, default=0, help="Limite en segundos (0 = sin limite)")

    sub.add_parser("summary", help="Conteo por estado, reasignados y duplicados")
    return parser


def main(argv=None) -> int:
    load_dotenv()
    args = build_parser().parse_args(argv)
    addr = args.addr or os.getenv("COORDINATOR_ADDR", "localhost:50051")
    client = Client(addr)
    try:
        out = getattr(client, args.command)(args)
    except ConnectionFailed:
        print(f"No pude conectar al coordinador en {addr}. ¿Está corriendo?")
        return 1
    except FileNotFoundError as e:
        print(json.dumps({"error": "FILE_NOT_FOUND", "detail": str(e)}, ensure_ascii=False))
        return 1
    except grpc.RpcError as e:
        print(json.dumps({"error": e.code().name, "detail": e.details()}, ensure_ascii=False))
        return 1
    finally:
        client.channel.close()
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
