"""Baseline secuencial del conjunto de referencia.

Desde la raiz del repositorio:

    python -m benchmark.baseline --dry-run
    python -m benchmark.baseline --models lineal
    python -m benchmark.baseline --models lineal mlp
    python -m benchmark.baseline --models lineal mlp cnn

Ejecutar MLP/CNN solo cuando sus implementaciones reales esten integradas.
Los tiempos locales son preliminares hasta aplicar el protocolo de medicion.
"""

import argparse
import copy
import json
import math
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from coordinator.grid import expand_configs
from pipelines.common import atomic_write_json
from shared.constants import DATA_VERSION, SEED
from shared.ids import make_job_id


EXPECTED_COUNTS = {
    "lineal": 8,
    "mlp": 18,
    "cnn": 8,
}

REQUIRED_METRICS = {
    "lineal": ("rmse_val", "r2_val", "rmse_test", "r2_test"),
    "mlp": ("rmse_val", "r2_val", "rmse_test", "r2_test"),
    "cnn": ("acc_val", "acc_test", "confusion_matrix_test"),
}


def build_plan(reference, models):
    """Usa la misma expansion y generacion de IDs del coordinador."""
    seed = int(reference.get("seed", SEED))
    jobs = []

    for model_type in models:
        spec = reference[model_type]
        configs = expand_configs(
            spec.get("base_config", {}),
            True,
            spec["grid"],
        )
        expected = EXPECTED_COUNTS[model_type]
        if len(configs) != expected:
            raise ValueError(
                f"{model_type}: se esperaban {expected} trabajos, "
                f"se generaron {len(configs)}"
            )

        for config in configs:
            jobs.append({
                "job_id": make_job_id(
                    model_type, config, DATA_VERSION, seed
                ),
                "model_type": model_type,
                "config": copy.deepcopy(config),
            })

    ids = [job["job_id"] for job in jobs]
    if len(ids) != len(set(ids)):
        raise ValueError("El plan contiene job_ids duplicados")

    return seed, jobs


def validate_inputs(data_dir, models):
    """Comprueba archivos y particiones antes de entrenar."""
    import numpy as np
    import pandas as pd

    filenames = {"objetos.csv", "split.json"}
    if "cnn" in models:
        filenames.update({"recortes.npy", "recortes_meta.csv"})

    for filename in sorted(filenames):
        path = data_dir / filename
        if not path.is_file():
            raise FileNotFoundError(path)

    with (data_dir / "split.json").open(encoding="utf-8-sig") as f:
        split = json.load(f)

    if set(split) != {"train", "val", "test"}:
        raise ValueError("split.json debe contener train, val y test")

    all_scenes = []
    for name in ("train", "val", "test"):
        scenes = split[name]
        if not isinstance(scenes, list) or not scenes:
            raise ValueError(f"Particion invalida o vacia: {name}")
        all_scenes.extend(scenes)

    if len(all_scenes) != len(set(all_scenes)):
        raise ValueError("Hay escenas repetidas entre particiones")

    table = pd.read_csv(data_dir / "objetos.csv")
    if "scene" not in table:
        raise ValueError("Falta scene en objetos.csv")
    if set(table["scene"]) != set(all_scenes):
        raise ValueError("Las escenas de objetos.csv no coinciden con el split")

    if "cnn" in models:
        images = np.load(
            data_dir / "recortes.npy",
            mmap_mode="r",
            allow_pickle=False,
        )
        meta = pd.read_csv(data_dir / "recortes_meta.csv")
        if images.ndim != 4 or images.shape[-1] != 3:
            raise ValueError("Se esperaban recortes RGB con formato NHWC")
        if images.dtype != np.uint8:
            raise ValueError("Los recortes deben tener tipo uint8")
        if len(images) != len(meta) or len(meta) == 0:
            raise ValueError("Recortes y metadatos no coinciden")
        if "scene" not in meta:
            raise ValueError("Falta scene en recortes_meta.csv")
        if not set(meta["scene"]).issubset(all_scenes):
            raise ValueError("Los recortes incluyen escenas desconocidas")
        for name, scenes in split.items():
            if not meta["scene"].isin(scenes).any():
                raise ValueError(f"No hay recortes para {name}")


def validate_metrics(model_type, metrics):
    """Valida estructura y valores; no demuestra que el modelo sea real."""
    if not isinstance(metrics, dict):
        raise TypeError("El pipeline debe devolver un diccionario")

    required = REQUIRED_METRICS[model_type] + ("train_seconds",)
    missing = [name for name in required if name not in metrics]
    if missing:
        raise ValueError(f"Faltan metricas: {missing}")

    for name in required:
        if name == "confusion_matrix_test":
            continue
        value = float(metrics[name])
        if not math.isfinite(value):
            raise ValueError(f"Metrica no finita: {name}")
        if name.startswith(("rmse_", "train_seconds")) and value < 0:
            raise ValueError(f"Metrica negativa: {name}")
        if name.startswith("acc_") and not 0 <= value <= 1:
            raise ValueError(f"Exactitud fuera de [0, 1]: {name}")

    # Evita guardar objetos que JSON no pueda representar.
    json.dumps(metrics, allow_nan=False)


def execute(args):
    with open(args.reference, encoding="utf-8-sig") as f:
        reference = json.load(f)

    seed, jobs = build_plan(reference, args.models)

    if args.dry_run:
        for job in jobs:
            config = json.dumps(job["config"], sort_keys=True)
            print(job["model_type"], job["job_id"], config)
        print(f"PLAN OK: {len(jobs)} trabajos secuenciales")
        return 0

    data_dir = Path(args.data_dir).resolve()
    validate_inputs(data_dir, args.models)

    # Importar antes del cronometro para excluir la carga del registro.
    from pipelines.registry import get_pipeline

    pipelines = {
        name: get_pipeline(name)
        for name in args.models
    }

    suffix = datetime.now().strftime("%Y%m%d_%H%M%S")
    suffix += "_" + uuid4().hex[:6]
    root = Path(
        args.out or f"benchmark/out/baseline_{suffix}"
    ).resolve()

    # Nunca reutiliza resultados o checkpoints de otra ejecucion.
    root.mkdir(parents=True, exist_ok=False)

    full_reference = set(args.models) == set(EXPECTED_COUNTS)
    report = {
        "state": "RUNNING",
        "scope": "reference_set" if full_reference else "selected_models",
        "complete_reference": False,
        "models": args.models,
        "seed": seed,
        "data_version": DATA_VERSION,
        "reference": str(Path(args.reference).resolve()),
        "data_dir": str(data_dir),
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "logical_cpus": os.cpu_count(),
            "fake_mode_env": os.getenv("FAKE_MODE"),
        },
        "expected_jobs": len(jobs),
        "jobs": [],
    }
    report_path = str(root / "summary.json")
    atomic_write_json(report_path, report)

    started = time.perf_counter()
    current_job = None

    try:
        for index, job in enumerate(jobs, start=1):
            current_job = job
            job_dir = root / "results" / job["job_id"]
            ckpt_dir = root / "checkpoints" / job["job_id"]
            job_dir.mkdir(parents=True)
            ckpt_dir.mkdir(parents=True)

            atomic_write_json(str(job_dir / "job.json"), {
                **job,
                "seed": seed,
                "data_version": DATA_VERSION,
            })

            print(
                f"[{index}/{len(jobs)}] "
                f"{job['model_type']} {job['job_id']}",
                flush=True,
            )

            job_started = time.perf_counter()
            metrics = pipelines[job["model_type"]](
                config=copy.deepcopy(job["config"]),
                seed=seed,
                data_dir=str(data_dir),
                out_dir=str(job_dir),
                ckpt_dir=str(ckpt_dir),
                progress_cb=None,
            )
            wall_seconds = time.perf_counter() - job_started
            validate_metrics(job["model_type"], metrics)

            atomic_write_json(str(job_dir / "metrics.json"), metrics)
            report["jobs"].append({
                **job,
                "state": "DONE",
                "node_id": "baseline",
                "metrics": metrics,
                "wall_seconds": wall_seconds,
            })
            atomic_write_json(report_path, report)
            current_job = None

        report["state"] = "DONE"
        report["complete_reference"] = full_reference

    except (Exception, KeyboardInterrupt) as exc:
        report["state"] = "FAILED"
        report["error"] = f"{type(exc).__name__}: {exc}"
        if current_job is not None:
            report["jobs"].append({
                **current_job,
                "state": "FAILED",
                "error": report["error"],
            })
        raise

    finally:
        report["total_wall_seconds"] = time.perf_counter() - started
        report["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
        atomic_write_json(report_path, report)

    print(f"BASELINE OK: {len(jobs)}/{len(jobs)}")
    print(f"Tiempo secuencial: {report['total_wall_seconds']:.3f} s")
    print(f"Reporte: {report_path}")
    return 0


def main():
    parser = argparse.ArgumentParser(
        description="Ejecutor secuencial del conjunto de referencia"
    )
    parser.add_argument(
        "--reference",
        default="shared/reference_set.json",
    )
    parser.add_argument("--data-dir", default="data")
    parser.add_argument(
        "--models",
        nargs="+",
        choices=list(EXPECTED_COUNTS),
        default=["lineal"],
    )
    parser.add_argument("--out")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if len(args.models) != len(set(args.models)):
        parser.error("No repitas modelos en --models")

    if not args.dry_run:
        fake_mode = os.getenv("FAKE_MODE", "").strip().lower()
        if fake_mode not in ("", "0", "false", "no", "off"):
            parser.error("Desactiva FAKE_MODE para ejecutar el baseline")

    return execute(args)


if __name__ == "__main__":
    sys.exit(main())