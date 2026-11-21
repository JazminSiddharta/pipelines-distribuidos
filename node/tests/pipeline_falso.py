"""Pipeline falso para probar la ejecución en proceso hijo (node/runner.py).

Tiene que vivir en un módulo importable: con multiprocessing "spawn" el proceso
hijo lo importa por nombre. Se controla con config:
    epochs      número de épocas (default 2)
    dormir_s    segundos de "entrenamiento" dentro de CADA época (default 0)
    fallar      si es True, lanza una excepción
    salir       si trae un número, el proceso muere con ese código (como un OOM)
"""

import json
import os
import time


def run(config, seed, data_dir, out_dir, ckpt_dir, progress_cb=None):
    epochs = int(config.get("epochs", 2))
    for epoch in range(1, epochs + 1):
        time.sleep(float(config.get("dormir_s", 0)))
        if config.get("salir") is not None:
            os._exit(int(config["salir"]))
        if config.get("fallar"):
            raise ValueError("pipeline roto a propósito")
        if progress_cb:
            progress_cb(epoch, epochs, 1.0 / epoch)
    metrics = {"rmse_val": 3.3, "train_seconds": 0.01, "pid": os.getpid()}
    with open(os.path.join(out_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f)
    return metrics
