"""Ejecuta secuencialmente trabajos del conjunto de referencia."""
import argparse
import json
import time
from datetime import datetime
from pathlib import Path
from uuid import uuid4

from coordinator.grid import expand_configs
from pipelines.common import atomic_write_json
from pipelines.registry import get_pipeline
from shared.constants import DATA_VERSION
from shared.ids import make_job_id


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", default="shared/reference_set.json")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--out")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    with open(args.reference, encoding="utf-8-sig") as f:
        reference = json.load(f)

    seed = int(reference["seed"])
    jobs = []
    spec = reference["lineal"]
    configs = expand_configs(spec["base_config"], True, spec["grid"])
    for config in configs:
        jobs.append({
            "job_id": make_job_id("lineal", config, DATA_VERSION, seed),
            "model_type": "lineal",
            "config": config,
        })

    if len(jobs) != 8 or len({job["job_id"] for job in jobs}) != 8:
        raise ValueError("Se esperaban 8 trabajos lineales distintos")

    if args.dry_run:
        for job in jobs:
            print(job["job_id"], json.dumps(job["config"], sort_keys=True))
        print("PLAN OK: 8 trabajos lineales secuenciales")
        return

    data = Path(args.data_dir).resolve()
    for filename in ("objetos.csv", "split.json"):
        if not (data / filename).is_file():
            raise FileNotFoundError(data / filename)

    run_name = datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid4().hex[:6]
    root = Path(args.out or f"benchmark/out/baseline_{run_name}").resolve()
    root.mkdir(parents=True, exist_ok=False)

    report = {
        "scope": "lineal_only",
        "complete_reference": False,
        "seed": seed,
        "data_version": DATA_VERSION,
        "data_dir": str(data),
        "jobs": [],
        "state": "RUNNING",
    }
    report_path = str(root / "summary.json")
    atomic_write_json(report_path, report)

    pipeline = get_pipeline("lineal")
    started = time.perf_counter()
    try:
        for index, job in enumerate(jobs, start=1):
            job_dir = root / "results" / job["job_id"]
            checkpoint_dir = root / "checkpoints" / job["job_id"]
            job_dir.mkdir(parents=True)
            checkpoint_dir.mkdir(parents=True)

            print(f"[{index}/{len(jobs)}] {job['job_id']}", flush=True)
            job_started = time.perf_counter()
            metrics = pipeline(
                config=job["config"],
                seed=seed,
                data_dir=str(data),
                out_dir=str(job_dir),
                ckpt_dir=str(checkpoint_dir),
            )
            report["jobs"].append({
                **job,
                "state": "DONE",
                "metrics": metrics,
                "wall_seconds": time.perf_counter() - job_started,
            })
            atomic_write_json(report_path, report)

        report["state"] = "DONE"
    except Exception as exc:
        report["state"] = "FAILED"
        report["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        report["total_wall_seconds"] = time.perf_counter() - started
        atomic_write_json(report_path, report)

    print(f"BASELINE LINEAL OK: {len(report['jobs'])}/8")
    print(f"Tiempo secuencial: {report['total_wall_seconds']:.3f} s")
    print(f"Reporte: {report_path}")


if __name__ == "__main__":
    main()
