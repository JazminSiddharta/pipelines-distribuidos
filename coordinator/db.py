import json
import os
import sqlite3
import threading
import time
from pathlib import Path

from shared.constants import (
    BREAKER_FAILS,
    BREAKER_OPEN_S,
    HEARTBEAT_INTERVAL_S,
    HEARTBEAT_MISSED_LIMIT,
    JOB_TIMEOUT_S,
    MAX_ATTEMPTS,
)


class CoordinatorDB:
    def __init__(self, db_path: str | None = None) -> None:
        if db_path is None:
            state_dir = os.getenv("STATE_DIR", "./state")
            db_path = str(Path(state_dir) / "coordinator.db")

        self.db_path = db_path
        if db_path != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)

        self._lock = threading.RLock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock, self._conn:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS jobs (
                    job_id TEXT PRIMARY KEY,
                    request_id TEXT NOT NULL,
                    experiment_id TEXT NOT NULL DEFAULT '',
                    model_type TEXT NOT NULL,
                    config_json TEXT NOT NULL,
                    seed INTEGER NOT NULL,
                    data_version TEXT NOT NULL,
                    state TEXT NOT NULL,
                    attempts INTEGER NOT NULL DEFAULT 0,
                    node_id TEXT NOT NULL DEFAULT '',
                    epoch INTEGER NOT NULL DEFAULT 0,
                    total_epochs INTEGER NOT NULL DEFAULT 0,
                    last_loss REAL NOT NULL DEFAULT 0.0,
                    metrics_json TEXT NOT NULL DEFAULT '',
                    model_path TEXT NOT NULL DEFAULT '',
                    train_seconds REAL NOT NULL DEFAULT 0.0,
                    error TEXT NOT NULL DEFAULT '',
                    assigned_at REAL NOT NULL DEFAULT 0.0,
                    created_at REAL NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS nodes (
                    node_id TEXT PRIMARY KEY,
                    state TEXT NOT NULL,
                    breaker_state TEXT NOT NULL DEFAULT 'CLOSED',
                    consecutive_fails INTEGER NOT NULL DEFAULT 0,
                    breaker_open_until REAL NOT NULL DEFAULT 0.0,
                    last_heartbeat REAL NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS counters (
                    name TEXT PRIMARY KEY,
                    value INTEGER NOT NULL DEFAULT 0
                )
                """
            )
            for counter_name in ("reassigned", "duplicates_discarded"):
                self._conn.execute(
                    "INSERT OR IGNORE INTO counters (name, value) VALUES (?, 0)",
                    (counter_name,),
                )

    def recover_on_startup(self) -> int:
        with self._lock, self._conn:
            cur = self._conn.execute(
                """
                UPDATE jobs
                SET state = 'PENDING', node_id = '', assigned_at = 0.0
                WHERE state = 'RUNNING'
                """
            )
            return cur.rowcount

    def submit_jobs(
        self,
        request_id: str,
        experiment_id: str,
        model_type: str,
        seed: int,
        data_version: str,
        jobs_spec: list[tuple[str, dict]],
    ) -> tuple[list[str], int]:
        now = time.time()
        all_job_ids: list[str] = []
        already_existing = 0

        with self._lock, self._conn:
            for job_id, config in jobs_spec:
                all_job_ids.append(job_id)
                row = self._conn.execute(
                    "SELECT job_id FROM jobs WHERE job_id = ?", (job_id,)
                ).fetchone()
                if row is not None:
                    already_existing += 1
                    continue

                self._conn.execute(
                    """
                    INSERT INTO jobs (
                        job_id, request_id, experiment_id, model_type,
                        config_json, seed, data_version, state, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, 'PENDING', ?)
                    """,
                    (
                        job_id,
                        request_id,
                        experiment_id,
                        model_type,
                        json.dumps(config, sort_keys=True),
                        seed,
                        data_version,
                        now,
                    ),
                )
        return all_job_ids, already_existing

    def get_job(self, job_id: str) -> dict | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM jobs WHERE job_id = ?", (job_id,)
            ).fetchone()
            return dict(row) if row else None

    def list_jobs(self, request_id: str = "", state: str = "") -> list[dict]:
        query = "SELECT * FROM jobs WHERE 1=1"
        params: list[str] = []
        if request_id:
            query += " AND request_id = ?"
            params.append(request_id)
        if state:
            query += " AND state = ?"
            params.append(state)
        query += " ORDER BY created_at ASC, job_id ASC"

        with self._lock:
            rows = self._conn.execute(query, params).fetchall()
            return [dict(r) for r in rows]

    def get_best_result(self, request_id: str) -> dict | None:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM jobs WHERE request_id = ? AND state = 'DONE'",
                (request_id,),
            ).fetchall()
            if not rows:
                return None

            best_job = None
            best_score = None
            for row in rows:
                job = dict(row)
                if not job["metrics_json"]:
                    continue
                metrics = json.loads(job["metrics_json"])
                if job["model_type"] == "cnn":
                    score = float(metrics.get("acc_val", -1.0))
                    if best_score is None or score > best_score:
                        best_score = score
                        best_job = job
                else:
                    score = float(metrics.get("rmse_val", float("inf")))
                    if best_score is None or score < best_score:
                        best_score = score
                        best_job = job
            return best_job

    def register_node(self, node_id: str) -> bool:
        now = time.time()
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO nodes (
                    node_id, state, breaker_state, consecutive_fails,
                    breaker_open_until, last_heartbeat
                ) VALUES (?, 'UP', 'CLOSED', 0, 0.0, ?)
                ON CONFLICT(node_id) DO UPDATE SET
                    state = 'UP',
                    breaker_state = 'CLOSED',
                    consecutive_fails = 0,
                    breaker_open_until = 0.0,
                    last_heartbeat = excluded.last_heartbeat
                """,
                (node_id, now),
            )
        return True

    def record_heartbeat(
        self, node_id: str, running_job_ids: list[str]
    ) -> tuple[bool, list[str]]:
        now = time.time()
        cancel_job_ids: list[str] = []

        with self._lock, self._conn:
            node = self._conn.execute(
                "SELECT * FROM nodes WHERE node_id = ?", (node_id,)
            ).fetchone()
            if node is None:
                return False, []

            new_state = "DEGRADED" if node["breaker_state"] == "OPEN" else "UP"
            self._conn.execute(
                "UPDATE nodes SET state = ?, last_heartbeat = ? WHERE node_id = ?",
                (new_state, now, node_id),
            )

            for jid in running_job_ids:
                job = self._conn.execute(
                    "SELECT state, node_id FROM jobs WHERE job_id = ?", (jid,)
                ).fetchone()
                if job is None or job["state"] != "RUNNING" or job["node_id"] != node_id:
                    cancel_job_ids.append(jid)

        return True, cancel_job_ids

    def pull_job(
        self, node_id: str, free_lineal: int, free_mlp: int, free_cnn: int
    ) -> dict | None:
        now = time.time()
        with self._lock, self._conn:
            node = self._conn.execute(
                "SELECT * FROM nodes WHERE node_id = ?", (node_id,)
            ).fetchone()
            if node is None or node["state"] == "DOWN":
                return None

            breaker_state = node["breaker_state"]
            if breaker_state == "OPEN":
                if now >= float(node["breaker_open_until"]):
                    breaker_state = "HALF_OPEN"
                    self._conn.execute(
                        "UPDATE nodes SET breaker_state = 'HALF_OPEN', state = 'UP' WHERE node_id = ?",
                        (node_id,),
                    )
                else:
                    return None

            if breaker_state == "HALF_OPEN":
                active_count = self._conn.execute(
                    "SELECT COUNT(*) AS c FROM jobs WHERE node_id = ? AND state = 'RUNNING'",
                    (node_id,),
                ).fetchone()["c"]
                if active_count >= 1:
                    return None

            allowed_types: list[str] = []
            if free_lineal > 0:
                allowed_types.append("lineal")
            if free_mlp > 0:
                allowed_types.append("mlp")
            if free_cnn > 0:
                allowed_types.append("cnn")

            if not allowed_types:
                return None

            placeholders = ",".join("?" for _ in allowed_types)
            job_row = self._conn.execute(
                f"""
                SELECT * FROM jobs
                WHERE state = 'PENDING' AND model_type IN ({placeholders})
                ORDER BY attempts ASC, created_at ASC, job_id ASC
                LIMIT 1
                """,
                allowed_types,
            ).fetchone()

            if job_row is None:
                return None

            job = dict(job_row)
            new_attempt = int(job["attempts"]) + 1
            self._conn.execute(
                """
                UPDATE jobs
                SET state = 'RUNNING',
                    node_id = ?,
                    attempts = ?,
                    epoch = 0,
                    last_loss = 0.0,
                    assigned_at = ?
                WHERE job_id = ?
                """,
                (node_id, new_attempt, now, job["job_id"]),
            )
            job["state"] = "RUNNING"
            job["node_id"] = node_id
            job["attempts"] = new_attempt
            job["assigned_at"] = now
            job["timeout_s"] = max(1, int(round(JOB_TIMEOUT_S.get(job["model_type"], 300) * float((os.getenv("TIMEOUT_SCALE") or "1.0")))))
            return job

    def report_progress(
        self, node_id: str, job_id: str, epoch: int, total_epochs: int, loss: float
    ) -> tuple[bool, str]:
        with self._lock, self._conn:
            job = self._conn.execute(
                "SELECT state, node_id FROM jobs WHERE job_id = ?", (job_id,)
            ).fetchone()
            if job is None:
                return False, "job_id no encontrado"
            if job["state"] != "RUNNING" or job["node_id"] != node_id:
                return False, "trabajo no asignado a este nodo o ya finalizado"

            self._conn.execute(
                """
                UPDATE jobs
                SET epoch = ?, total_epochs = ?, last_loss = ?
                WHERE job_id = ?
                """,
                (epoch, total_epochs, loss, job_id),
            )
            return True, "progreso registrado"

    def report_result(
        self,
        node_id: str,
        job_id: str,
        attempt: int,
        success: bool,
        metrics_json: str,
        model_path: str,
        train_seconds: float,
        error: str,
    ) -> tuple[bool, str, str]:
        """Devuelve (accepted, detail, event_type)."""
        now = time.time()
        with self._lock, self._conn:
            job = self._conn.execute(
                "SELECT * FROM jobs WHERE job_id = ?", (job_id,)
            ).fetchone()
            if job is None:
                return False, "job_id no encontrado", ""

            if (
                job["state"] != "RUNNING"
                or job["node_id"] != node_id
                or (attempt > 0 and int(job["attempts"]) != attempt)
            ):
                self._conn.execute(
                    "UPDATE counters SET value = value + 1 WHERE name = 'duplicates_discarded'"
                )
                return False, "resultado duplicado o obsoleto descartado", "DUPLICATE_DISCARDED"

            if success:
                self._conn.execute(
                    """
                    UPDATE jobs
                    SET state = 'DONE',
                        metrics_json = ?,
                        model_path = ?,
                        train_seconds = ?,
                        error = ''
                    WHERE job_id = ?
                    """,
                    (metrics_json, model_path, train_seconds, job_id),
                )
                self._conn.execute(
                    """
                    UPDATE nodes
                    SET consecutive_fails = 0,
                        breaker_state = 'CLOSED',
                        breaker_open_until = 0.0,
                        state = CASE WHEN state = 'DOWN' THEN 'DOWN' ELSE 'UP' END
                    WHERE node_id = ?
                    """,
                    (node_id,),
                )
                return True, "resultado guardado", "JOB_DONE"

            # Manejo de fallo del trabajo y Circuit Breaker del nodo
            node = self._conn.execute(
                "SELECT * FROM nodes WHERE node_id = ?", (node_id,)
            ).fetchone()
            if node is not None:
                fails = int(node["consecutive_fails"]) + 1
                if node["breaker_state"] == "HALF_OPEN" or fails >= BREAKER_FAILS:
                    self._conn.execute(
                        """
                        UPDATE nodes
                        SET consecutive_fails = ?,
                            breaker_state = 'OPEN',
                            breaker_open_until = ?,
                            state = CASE WHEN state = 'DOWN' THEN 'DOWN' ELSE 'DEGRADED' END
                        WHERE node_id = ?
                        """,
                        (fails, now + BREAKER_OPEN_S, node_id),
                    )
                else:
                    self._conn.execute(
                        "UPDATE nodes SET consecutive_fails = ? WHERE node_id = ?",
                        (fails, node_id),
                    )

            if int(job["attempts"]) < MAX_ATTEMPTS:
                self._conn.execute(
                    """
                    UPDATE jobs
                    SET state = 'PENDING',
                        node_id = '',
                        assigned_at = 0.0,
                        error = ?
                    WHERE job_id = ?
                    """,
                    (error, job_id),
                )
                self._conn.execute(
                    "UPDATE counters SET value = value + 1 WHERE name = 'reassigned'"
                )
                return True, "fallo registrado; trabajo reencolado", "JOB_REASSIGNED"

            self._conn.execute(
                """
                UPDATE jobs
                SET state = 'FAILED',
                    error = ?
                WHERE job_id = ?
                """,
                (error or "max_attempts alcanzado", job_id),
            )
            return True, "trabajo marcado como FAILED", "JOB_FAILED"

    def sweep_timeouts_and_nodes(self) -> list[dict]:
        """Revisa nodos sin heartbeat (> 6 s) y trabajos expirados."""
        now = time.time()
        dead_cutoff = now - (HEARTBEAT_INTERVAL_S * HEARTBEAT_MISSED_LIMIT)
        events: list[dict] = []

        with self._lock, self._conn:
            # 1. Detectar nodos que dejaron de mandar heartbeat
            stale_nodes = self._conn.execute(
                "SELECT node_id FROM nodes WHERE state != 'DOWN' AND last_heartbeat < ?",
                (dead_cutoff,),
            ).fetchall()

            for nrow in stale_nodes:
                nid = nrow["node_id"]
                self._conn.execute(
                    "UPDATE nodes SET state = 'DOWN' WHERE node_id = ?", (nid,)
                )
                events.append({"type": "NODE_DOWN", "node_id": nid, "job_id": ""})

                orphan_jobs = self._conn.execute(
                    "SELECT * FROM jobs WHERE state = 'RUNNING' AND node_id = ?",
                    (nid,),
                ).fetchall()
                for jrow in orphan_jobs:
                    if int(jrow["attempts"]) < MAX_ATTEMPTS:
                        self._conn.execute(
                            """
                            UPDATE jobs
                            SET state = 'PENDING', node_id = '', assigned_at = 0.0,
                                error = 'nodo caido'
                            WHERE job_id = ?
                            """,
                            (jrow["job_id"],),
                        )
                        self._conn.execute(
                            "UPDATE counters SET value = value + 1 WHERE name = 'reassigned'"
                        )
                        events.append(
                            {"type": "JOB_REASSIGNED", "node_id": nid, "job_id": jrow["job_id"]}
                        )
                    else:
                        self._conn.execute(
                            """
                            UPDATE jobs
                            SET state = 'FAILED', error = 'nodo caido tras max_attempts'
                            WHERE job_id = ?
                            """,
                            (jrow["job_id"],),
                        )
                        events.append(
                            {"type": "JOB_FAILED", "node_id": nid, "job_id": jrow["job_id"]}
                        )

            # 2. Detectar trabajos RUNNING que excedieron su timeout
            running_jobs = self._conn.execute(
                "SELECT * FROM jobs WHERE state = 'RUNNING'"
            ).fetchall()
            for jrow in running_jobs:
                limit_s = float(JOB_TIMEOUT_S.get(jrow["model_type"], 300)) * float((os.getenv("TIMEOUT_SCALE") or "1.0"))
                if now - float(jrow["assigned_at"]) > limit_s:
                    jid = jrow["job_id"]
                    nid = jrow["node_id"]
                    if int(jrow["attempts"]) < MAX_ATTEMPTS:
                        self._conn.execute(
                            """
                            UPDATE jobs
                            SET state = 'PENDING', node_id = '', assigned_at = 0.0,
                                error = 'timeout de ejecucion'
                            WHERE job_id = ?
                            """,
                            (jid,),
                        )
                        self._conn.execute(
                            "UPDATE counters SET value = value + 1 WHERE name = 'reassigned'"
                        )
                        events.append({"type": "JOB_REASSIGNED", "node_id": nid, "job_id": jid})
                    else:
                        self._conn.execute(
                            """
                            UPDATE jobs
                            SET state = 'FAILED', error = 'timeout tras max_attempts'
                            WHERE job_id = ?
                            """,
                            (jid,),
                        )
                        events.append({"type": "JOB_FAILED", "node_id": nid, "job_id": jid})

        return events

    def get_snapshot_data(self) -> dict:
        now = time.time()
        with self._lock:
            nodes_rows = self._conn.execute(
                "SELECT * FROM nodes ORDER BY node_id ASC"
            ).fetchall()
            jobs_rows = self._conn.execute("SELECT * FROM jobs").fetchall()

            running_by_node: dict[str, list[str]] = {}
            counts = {"PENDING": 0, "RUNNING": 0, "DONE": 0, "FAILED": 0}
            for j in jobs_rows:
                st = j["state"]
                if st in counts:
                    counts[st] += 1
                if st == "RUNNING" and j["node_id"]:
                    running_by_node.setdefault(j["node_id"], []).append(j["job_id"])

            nodes_list = []
            for n in nodes_rows:
                b_state = n["breaker_state"]
                if b_state == "OPEN" and now >= float(n["breaker_open_until"]):
                    b_state = "HALF_OPEN"
                nodes_list.append(
                    {
                        "node_id": n["node_id"],
                        "state": n["state"],
                        "breaker": b_state,
                        "running_job_ids": running_by_node.get(n["node_id"], []),
                    }
                )

            return {
                "nodes": nodes_list,
                "pending": counts["PENDING"],
                "running": counts["RUNNING"],
                "done": counts["DONE"],
                "failed": counts["FAILED"],
                "reassigned": self.get_counter("reassigned"),
                "duplicates_discarded": self.get_counter("duplicates_discarded"),
            }

    def get_counter(self, name: str) -> int:
        with self._lock:
            row = self._conn.execute(
                "SELECT value FROM counters WHERE name = ?", (name,)
            ).fetchone()
            return int(row["value"]) if row else 0

    def increment_counter(self, name: str, delta: int = 1) -> int:
        with self._lock, self._conn:
            self._conn.execute(
                "UPDATE counters SET value = value + ? WHERE name = ?",
                (delta, name),
            )
            row = self._conn.execute(
                "SELECT value FROM counters WHERE name = ?", (name,)
            ).fetchone()
            return int(row["value"]) if row else 0

    def close(self) -> None:
        with self._lock:
            self._conn.close()
