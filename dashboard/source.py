"""Fuentes de datos del dashboard.

Hay dos fuentes con la misma interfaz:
  - FakeSource: simula nodos, trabajos y fallas (eventos cada 0.5 s). Sirve para
    desarrollar el dashboard sin coordinador.
  - GrpcSource: se conecta al coordinador real (GetSnapshot + ListJobs + StreamEvents).

Interfaz comun:
  start(on_event)  -> arranca hilos; on_event(evento_dict) se llama por cada evento.
  get_state()      -> dict con nodes, counters, jobs, connected, error.

Un evento tiene la forma de la seccion 6.5 de la guia:
  {"ts_ms": int, "type": str, "node_id": str, "job_id": str, "payload_json": str}
"""
import json
import random
import threading
import time

from shared.constants import (
    BULKHEAD,
    MAX_ATTEMPTS,
    NODE_MAX_TOTAL,
    RETRY_BASE_S,
    RETRY_CAP_S,
    RETRY_FACTOR,
    RPC_DEADLINE_S,
)

JOB_ORDER = {"RUNNING": 0, "PENDING": 1, "FAILED": 2, "DONE": 3}
MAX_JOBS_SHOWN = 40


def now_ms() -> int:
    return int(time.time() * 1000)


def make_event(type_: str, node_id: str = "", job_id: str = "", **payload) -> dict:
    return {
        "ts_ms": now_ms(),
        "type": type_,
        "node_id": node_id,
        "job_id": job_id,
        "payload_json": json.dumps(payload) if payload else "",
    }


def sort_jobs(jobs: list) -> list:
    return sorted(jobs, key=lambda j: (JOB_ORDER.get(j["state"], 9), j["job_id"]))[:MAX_JOBS_SHOWN]


def count_states(jobs: list) -> dict:
    counters = {"pending": 0, "running": 0, "done": 0, "failed": 0}
    for j in jobs:
        key = j["state"].lower()
        if key in counters:
            counters[key] += 1
    return counters


class Source:
    name = "base"

    def start(self, on_event):
        raise NotImplementedError

    def get_state(self) -> dict:
        raise NotImplementedError


# ---------------------------------------------------------------------------
# Fuente falsa
# ---------------------------------------------------------------------------
class FakeSource(Source):
    """Simulador: reparte trabajos entre nodos respetando el bulkhead, avanza
    epocas, tumba nodos, abre breakers y genera reasignaciones y duplicados."""

    name = "fake"

    def __init__(self, tick_s: float = 0.5, num_nodes: int = 3, seed=None):
        self.tick_s = tick_s
        self.rng = random.Random(seed)
        # RLock: el hub llama get_state() dentro de on_event, en el mismo hilo que ya tiene el candado.
        self.lock = threading.RLock()
        self.nodes = {
            f"node{i}": {"node_id": f"node{i}", "state": "ALIVE", "breaker": "CLOSED",
                         "running_job_ids": [], "down_until": 0, "q_until": 0}
            for i in range(1, num_nodes + 1)
        }
        self.jobs = {}
        self.reassigned = 0
        self.duplicates = 0
        self.tick = 0
        self.idle_ticks = 0
        self.req_n = 0
        self.on_event = None

    # -- utilidades -------------------------------------------------------
    def _hex(self, n: int) -> str:
        return "".join(self.rng.choice("0123456789abcdef") for _ in range(n))

    def _emit(self, ev: dict):
        if self.on_event:
            self.on_event(ev)

    def _free_slots(self, node: dict) -> dict:
        running = [self.jobs[j]["model_type"] for j in node["running_job_ids"]]
        total_free = NODE_MAX_TOTAL - len(running)
        return {m: min(BULKHEAD[m] - running.count(m), total_free) for m in BULKHEAD}

    # -- ciclo ------------------------------------------------------------
    def start(self, on_event):
        self.on_event = on_event
        threading.Thread(target=self._loop, daemon=True, name="fake-source").start()

    def _loop(self):
        with self.lock:
            for nid in self.nodes:
                self._emit(make_event("NODE_UP", node_id=nid))
            self._submit_batch()
        while True:
            time.sleep(self.tick_s)
            with self.lock:
                self._step()

    def _submit_batch(self):
        self.req_n += 1
        request_id = "req_" + self._hex(12)
        exp = f"FAKE-{self.req_n:02d}"
        plan = [("lineal", 0)] * 8 + [("mlp", 10)] * 2 + [("cnn", 15)] * 4
        for model, epochs in plan:
            job_id = "job_" + self._hex(16)
            self.jobs[job_id] = {
                "job_id": job_id, "state": "PENDING", "model_type": model,
                "config_json": "{}", "attempts": 0, "node_id": "", "epoch": 0,
                "total_epochs": epochs, "last_loss": 0.0, "request_id": request_id,
                "experiment_id": exp, "remaining": self.rng.randint(2, 4),
            }
            self._emit(make_event("JOB_SUBMITTED", job_id=job_id, model_type=model,
                                  request_id=request_id, experiment_id=exp))

    def _finish(self, job: dict, node: dict):
        job["state"] = "DONE"
        if job["job_id"] in node["running_job_ids"]:
            node["running_job_ids"].remove(job["job_id"])
        if job["model_type"] == "cnn":
            metrics = {"acc_val": round(self.rng.uniform(0.7, 0.85), 3)}
        else:
            metrics = {"rmse_val": round(self.rng.uniform(3.5, 5.0), 3)}
        self._emit(make_event("JOB_DONE", node_id=node["node_id"], job_id=job["job_id"], **metrics))
        # Un trabajo reasignado a veces recibe el resultado tardio del nodo viejo.
        prev = job.get("prev_node")
        if prev and self.rng.random() < 0.6:
            self.duplicates += 1
            self._emit(make_event("DUPLICATE_DISCARDED", node_id=prev, job_id=job["job_id"]))

    def _requeue_jobs_of(self, node: dict, reason: str):
        for job_id in list(node["running_job_ids"]):
            job = self.jobs[job_id]
            job["prev_node"] = node["node_id"]
            job["node_id"] = ""
            if job["attempts"] >= MAX_ATTEMPTS:
                job["state"] = "FAILED"
                self._emit(make_event("JOB_FAILED", node_id=node["node_id"], job_id=job_id,
                                      reason="max_attempts"))
            else:
                job["state"] = "PENDING"
                self.reassigned += 1
                self._emit(make_event("JOB_REASSIGNED", node_id=node["node_id"], job_id=job_id,
                                      reason=reason, attempt=job["attempts"] + 1))
        node["running_job_ids"] = []

    def _step(self):
        self.tick += 1

        # 1. Recuperaciones
        for node in self.nodes.values():
            if node["state"] == "DOWN" and self.tick >= node["down_until"]:
                node["state"] = "ALIVE"
                self._emit(make_event("NODE_UP", node_id=node["node_id"]))
            if node["state"] == "QUARANTINED" and self.tick >= node["q_until"]:
                node["state"], node["breaker"] = "ALIVE", "CLOSED"
                self._emit(make_event("BREAKER_CLOSED", node_id=node["node_id"]))

        # 2. Avance de los trabajos en ejecucion
        for node in self.nodes.values():
            for job_id in list(node["running_job_ids"]):
                job = self.jobs[job_id]
                if job["total_epochs"] == 0:          # lineal: sin epocas
                    job["remaining"] -= 1
                    if job["remaining"] <= 0:
                        self._finish(job, node)
                    continue
                job["epoch"] += 1
                base = 2.0 if job["model_type"] == "cnn" else 30.0
                job["last_loss"] = round(base * (0.85 ** job["epoch"]) * self.rng.uniform(0.95, 1.05), 4)
                self._emit(make_event("JOB_PROGRESS", node_id=node["node_id"], job_id=job_id,
                                      epoch=job["epoch"], total_epochs=job["total_epochs"],
                                      loss=job["last_loss"]))
                if job["epoch"] >= job["total_epochs"]:
                    self._finish(job, node)

        # 3. Fallas inyectadas
        alive = [n for n in self.nodes.values() if n["state"] == "ALIVE"]
        if self.tick % 30 == 0 and len(alive) >= 2:
            busy = [n for n in alive if n["running_job_ids"]] or alive
            victim = self.rng.choice(busy)
            victim["state"], victim["down_until"] = "DOWN", self.tick + 20
            self._emit(make_event("NODE_DOWN", node_id=victim["node_id"], reason="heartbeat_missed"))
            self._requeue_jobs_of(victim, "node_down")
        elif self.tick % 55 == 0 and len(alive) >= 2:
            victim = self.rng.choice(alive)
            victim["state"], victim["breaker"], victim["q_until"] = "QUARANTINED", "OPEN", self.tick + 12
            self._emit(make_event("BREAKER_OPEN", node_id=victim["node_id"], fails=3))
            self._requeue_jobs_of(victim, "breaker_open")

        # 4. Reparto (pull): cada nodo vivo toma trabajos segun sus cupos libres
        for node in self.nodes.values():
            if node["state"] != "ALIVE":
                continue
            for job in self.jobs.values():
                if job["state"] != "PENDING":
                    continue
                if self._free_slots(node)[job["model_type"]] <= 0:
                    continue
                job.update(state="RUNNING", node_id=node["node_id"], epoch=0,
                           remaining=self.rng.randint(2, 4))
                job["attempts"] += 1
                node["running_job_ids"].append(job["job_id"])
                self._emit(make_event("JOB_ASSIGNED", node_id=node["node_id"], job_id=job["job_id"],
                                      attempt=job["attempts"]))

        # 5. Si todo termino, se envia otra peticion tras una pausa
        active = any(j["state"] in ("PENDING", "RUNNING") for j in self.jobs.values())
        if active:
            self.idle_ticks = 0
        else:
            self.idle_ticks += 1
            if self.idle_ticks >= 6:
                self.jobs = {k: v for k, v in self.jobs.items() if v["state"] == "FAILED"}
                self._submit_batch()

    def get_state(self) -> dict:
        with self.lock:
            nodes = [{k: n[k] for k in ("node_id", "state", "breaker")} |
                     {"running_job_ids": list(n["running_job_ids"])} for n in self.nodes.values()]
            jobs = [{k: v for k, v in j.items() if k not in ("remaining", "prev_node")}
                    for j in self.jobs.values()]
            counters = count_states(jobs)
            counters.update(reassigned=self.reassigned, duplicates_discarded=self.duplicates)
        return {"nodes": nodes, "counters": counters, "jobs": sort_jobs(jobs),
                "connected": True, "error": ""}


# ---------------------------------------------------------------------------
# Fuente real (coordinador por gRPC)
# ---------------------------------------------------------------------------
class GrpcSource(Source):
    """Lee GetSnapshot y ListJobs cada segundo y escucha StreamEvents.
    Si se corta la conexion, reintenta con backoff y jitter completo."""

    name = "grpc"

    def __init__(self, addr: str, poll_s: float = 1.0):
        import grpc
        from shared import pipelines_pb2 as pb, pipelines_pb2_grpc as rpc

        self.grpc, self.pb = grpc, pb
        self.addr = addr
        self.poll_s = poll_s
        self.stub = rpc.CoordinatorStub(grpc.insecure_channel(addr))
        self.lock = threading.Lock()
        self.state = {"nodes": [], "counters": {}, "jobs": [], "connected": False,
                      "error": f"Conectando a {addr}..."}

    def start(self, on_event):
        threading.Thread(target=self._poll_loop, daemon=True, name="grpc-poll").start()
        threading.Thread(target=self._stream_loop, args=(on_event,), daemon=True,
                         name="grpc-stream").start()

    @staticmethod
    def _job_to_dict(j) -> dict:
        return {"job_id": j.job_id, "state": j.state, "model_type": j.model_type,
                "config_json": j.config_json, "attempts": j.attempts, "node_id": j.node_id,
                "epoch": j.epoch, "total_epochs": j.total_epochs, "last_loss": j.last_loss,
                "request_id": j.request_id, "experiment_id": j.experiment_id}

    def _poll_loop(self):
        while True:
            try:
                snap = self.stub.GetSnapshot(self.pb.Empty(), timeout=RPC_DEADLINE_S)
                listed = self.stub.ListJobs(self.pb.ListJobsRequest(), timeout=RPC_DEADLINE_S)
                state = {
                    "nodes": [{"node_id": n.node_id, "state": n.state, "breaker": n.breaker,
                               "running_job_ids": list(n.running_job_ids)} for n in snap.nodes],
                    "counters": {"pending": snap.pending, "running": snap.running,
                                 "done": snap.done, "failed": snap.failed,
                                 "reassigned": snap.reassigned,
                                 "duplicates_discarded": snap.duplicates_discarded},
                    "jobs": sort_jobs([self._job_to_dict(j) for j in listed.jobs]),
                    "connected": True, "error": "",
                }
            except self.grpc.RpcError as e:
                with self.lock:
                    self.state["connected"] = False
                    self.state["error"] = f"No pude conectar al coordinador en {self.addr} ({e.code().name})"
            else:
                with self.lock:
                    self.state = state
            time.sleep(self.poll_s)

    def _stream_loop(self, on_event):
        attempt = 0
        while True:
            try:
                for ev in self.stub.StreamEvents(self.pb.Empty()):
                    attempt = 0
                    on_event({"ts_ms": ev.ts_ms, "type": ev.type, "node_id": ev.node_id,
                              "job_id": ev.job_id, "payload_json": ev.payload_json})
            except self.grpc.RpcError:
                pass
            wait = random.uniform(0, min(RETRY_CAP_S, RETRY_BASE_S * RETRY_FACTOR ** attempt))
            attempt += 1
            time.sleep(wait)

    def get_state(self) -> dict:
        with self.lock:
            return dict(self.state)
