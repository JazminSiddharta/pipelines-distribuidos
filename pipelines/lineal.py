import json
import os
import time


def run(
    config: dict,
    seed: int,
    data_dir: str,
    out_dir: str,
    ckpt_dir: str,
    progress_cb=None,
) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()
    time.sleep(0.2)
    metrics = {
        "rmse_val": 4.21,
        "r2_val": 0.63,
        "rmse_test": 4.55,
        "r2_test": 0.60,
        "train_seconds": round(time.time() - t0, 3),
    }
    with open(os.path.join(out_dir, "model.joblib"), "wb") as f:
        f.write(b"fake-lineal-model")
    with open(os.path.join(out_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f)
    return metrics
