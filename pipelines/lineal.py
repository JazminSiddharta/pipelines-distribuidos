"""Pipeline de regresion lineal (Ridge / Lasso) sobre objetos.csv."""
import argparse
import os
import sys
import tempfile
import time

import joblib
import numpy as np
from sklearn.linear_model import Lasso, Ridge
from sklearn.metrics import mean_squared_error, r2_score

from pipelines.common import atomic_write, atomic_write_json, load_tabular, seed_everything
from shared.constants import SEED, TARGET_DEFAULT


def _rmse(y, pred) -> float:
    return float(np.sqrt(mean_squared_error(y, pred)))


def run(
    config: dict,
    seed: int,
    data_dir: str,
    out_dir: str,
    ckpt_dir: str,
    progress_cb=None,
) -> dict:
    t0 = time.time()
    os.makedirs(out_dir, exist_ok=True)
    seed_everything(seed)

    regularizer = config.get("regularizer", "ridge")
    alpha = float(config.get("alpha", 1.0))
    use_scaler = bool(config.get("scaler", True))
    target = config.get("target", TARGET_DEFAULT)

    if regularizer == "ridge":
        model = Ridge(alpha=alpha)
    elif regularizer == "lasso":
        model = Lasso(alpha=alpha, max_iter=10000)
    else:
        raise ValueError(f"regularizer invalido: {regularizer}")

    d = load_tabular(data_dir, target=target, scaler=use_scaler)
    model.fit(d["X_train"], d["y_train"])

    if progress_cb:  # el lineal no tiene epocas: reporta 1 de 1
        progress_cb(1, 1, float(mean_squared_error(d["y_train"], model.predict(d["X_train"]))))

    pred_val = model.predict(d["X_val"])
    pred_test = model.predict(d["X_test"])
    metrics = {
        "rmse_val": round(_rmse(d["y_val"], pred_val), 6),
        "r2_val": round(float(r2_score(d["y_val"], pred_val)), 6),
        "rmse_test": round(_rmse(d["y_test"], pred_test), 6),
        "r2_test": round(float(r2_score(d["y_test"], pred_test)), 6),
        "train_seconds": round(time.time() - t0, 3),
    }

    bundle = {"model": model, "scaler": d["scaler"], "features": d["feature_names"]}
    atomic_write(os.path.join(out_dir, "model.joblib"), lambda tmp: joblib.dump(bundle, tmp))
    atomic_write_json(os.path.join(out_dir, "metrics.json"), metrics)
    return metrics


def _demo(check: bool) -> int:
    from pipelines.make_fake_data import generate

    cfg = {"regularizer": "ridge", "alpha": 1.0, "scaler": True}
    with tempfile.TemporaryDirectory() as tmp:
        data = os.path.join(tmp, "data")
        generate(data)
        m1 = run(cfg, SEED, data, os.path.join(tmp, "o1"), os.path.join(tmp, "c1"))
        print(m1)
        if not check:
            return 0
        m2 = run(cfg, SEED, data, os.path.join(tmp, "o2"), os.path.join(tmp, "c2"))
        a = {k: v for k, v in m1.items() if k != "train_seconds"}
        b = {k: v for k, v in m2.items() if k != "train_seconds"}
        ok = a == b
        print("DETERMINISTA OK" if ok else f"NO DETERMINISTA: {a} != {b}")
        return 0 if ok else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    if args.demo:
        sys.exit(_demo(args.check))
    ap.print_help()