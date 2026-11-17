import json
import os
import sqlite3
import threading
import time
from pathlib import Path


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
