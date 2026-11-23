"""Compara resultados del baseline con una ejecucion distribuida."""
import argparse
import hashlib
import json
import math
from pathlib import Path

REQUIRED = {
    "lineal": {"rmse_val", "r2_val", "rmse_test", "r2_test"},
    "mlp": {"rmse_val", "r2_val", "rmse_test", "r2_test"},
    "cnn": {"acc_val", "acc_test", "confusion_matrix_test"},
}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def index_jobs(data, label):
    jobs = data if isinstance(data, list) else data["jobs"]
    if not isinstance(jobs, list) or len(jobs) != 34:
        raise ValueError(f"{label}: se requieren exactamente 34 trabajos")
    indexed = {}
    for job in jobs:
        job_id = job["job_id"]
        if job_id in indexed:
            raise ValueError(f"{label}: job_id duplicado: {job_id}")
        indexed[job_id] = job
    return indexed


def differences(a, b, path, atol):
    if isinstance(a, dict) and isinstance(b, dict):
        result = []
        for key in sorted(set(a) | set(b)):
            field = f"{path}.{key}"
            if key not in a or key not in b:
                result.append(f"{field}: campo ausente")
            else:
                result.extend(differences(a[key], b[key], field, atol))
        return result
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return [f"{path}: longitudes distintas"]
        return [
            item
            for i, (x, y) in enumerate(zip(a, b))
            for item in differences(x, y, f"{path}[{i}]", atol)
        ]
    numeric = lambda x: isinstance(x, (int, float)) and not isinstance(x, bool)
    if numeric(a) and numeric(b):
        equal = (
            math.isfinite(a) and math.isfinite(b)
            and math.isclose(a, b, rel_tol=0.0, abs_tol=atol)
        )
    else:
        equal = type(a) is type(b) and a == b
    return [] if equal else [f"{path}: baseline={a!r}, distribuido={b!r}"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--distributed", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--atol", type=float, default=0.0)
    args = parser.parse_args()
    if not math.isfinite(args.atol) or args.atol < 0:
        parser.error("--atol debe ser finito y no negativo")

    baseline = index_jobs(read_json(args.baseline), "baseline")
    distributed = index_jobs(read_json(args.distributed), "distribuido")
    errors = []
    missing = sorted(set(baseline) - set(distributed))
    extra = sorted(set(distributed) - set(baseline))
    if missing:
        errors.append(f"Faltan job_ids: {missing}")
    if extra:
        errors.append(f"Sobran job_ids: {extra}")

    matched = 0
    counts = {}
    for job_id in sorted(set(baseline) & set(distributed)):
        a, b = baseline[job_id], distributed[job_id]
        current = []
        for side, job in (("baseline", a), ("distribuido", b)):
            if job.get("state") != "DONE":
                current.append(f"{side}: estado distinto de DONE")
        for field in ("model_type", "config"):
            if field not in a or field not in b:
                current.append(f"{field}: campo ausente")
            else:
                current.extend(differences(a[field], b[field], field, 0.0))

        model = a.get("model_type")
        if model not in REQUIRED:
            current.append(f"Modelo desconocido: {model}")
        metrics = []
        for side, job in (("baseline", a), ("distribuido", b)):
            value = job.get("metrics")
            if not isinstance(value, dict):
                current.append(f"{side}: metrics ausente o invalido")
                value = {}
            value = {k: v for k, v in value.items() if k != "train_seconds"}
            for key in REQUIRED.get(model, set()):
                if key not in value:
                    current.append(f"{side}: falta metrica {key}")
            metrics.append(value)

        current.extend(differences(metrics[0], metrics[1], "metrics", args.atol))
        if current:
            errors.extend(f"{job_id}: {message}" for message in current)
        else:
            matched += 1
        counts[model] = counts.get(model, 0) + 1

    if counts != {"lineal": 8, "mlp": 18, "cnn": 8}:
        errors.append(f"Distribucion de modelos inesperada: {counts}")

    report = {
        "status": "PASS" if not errors else "FAIL",
        "baseline": args.baseline,
        "distributed": args.distributed,
        "sha256": {
            name: hashlib.sha256(Path(path).read_bytes()).hexdigest()
            for name, path in (
                ("baseline", args.baseline),
                ("distributed", args.distributed),
            )
        },
        "expected_jobs": 34,
        "matched_jobs": matched,
        "models": counts,
        "absolute_tolerance": args.atol,
        "relative_tolerance": 0.0,
        "excluded_metric": "train_seconds",
        "note": (
            "Los resultados distribuidos corresponden a la nueva corrida "
            "de T1 reportada en 407.8 s. El tiempo oficial de rendimiento "
            "permanece en 217.2979973 s; son ejecuciones distintas."
        ),
        "difference_count": len(errors),
        "differences": errors,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(f"COMPARE_METRICS {report['status']}")
    print(f"Trabajos coincidentes: {matched}/34")
    print(f"Diferencias: {len(errors)}")
    print(f"Tolerancia absoluta: {args.atol}; relativa: 0")
    print("Excluido: train_seconds")
    print(f"Reporte: {out}")
    for message in errors:
        print(message)
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
