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
    epochs = int(config.get("epochs", 2))
    t0 = time.time()
    for ep in range(1, min(epochs, 3) + 1):
        time.sleep(0.1)
        if progress_cb:
            progress_cb(ep, epochs, round(1.0 / ep, 4))
    metrics = {
        "rmse_val": 3.85,
        "r2_val": 0.68,
        "rmse_test": 4.02,
        "r2_test": 0.65,
        "train_seconds": round(time.time() - t0, 3),
    }
    with open(os.path.join(out_dir, "model.pt"), "wb") as f:
        f.write(b"fake-mlp-model")
    with open(os.path.join(out_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f)
    return metrics
