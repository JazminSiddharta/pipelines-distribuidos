"""Pipeline MLP (PyTorch CPU) para predecir num_lidar_pts sobre objetos.csv."""
import argparse
import os
import sys
import tempfile
import time

import numpy as np
import torch
from torch import nn

from pipelines.common import (
    atomic_write,
    atomic_write_json,
    load_tabular,
    seed_everything,
)
from shared.constants import CKPT_EVERY_EPOCHS, SEED, TARGET_DEFAULT


def _build(n_in: int, hidden_layers: list) -> nn.Sequential:
    layers, prev = [], n_in
    for h in hidden_layers:
        layers += [nn.Linear(prev, int(h)), nn.ReLU()]
        prev = int(h)
    layers.append(nn.Linear(prev, 1))
    return nn.Sequential(*layers)


def _predict(model, X: np.ndarray) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        return model(torch.from_numpy(X).float()).squeeze(1).numpy()


def _rmse_r2(y: np.ndarray, pred: np.ndarray):
    mse = float(np.mean((y - pred) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - float(np.sum((y - pred) ** 2)) / ss_tot if ss_tot > 0 else 0.0
    return mse ** 0.5, r2


def _save_ckpt(path: str, model, opt, epoch: int) -> None:
    state = {"model": model.state_dict(), "opt": opt.state_dict(), "epoch": epoch}
    atomic_write(path, lambda tmp: torch.save(state, tmp))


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
    os.makedirs(ckpt_dir, exist_ok=True)
    seed_everything(seed)

    hidden = config.get("hidden_layers", [64, 32])
    lr = float(config.get("learning_rate", 0.001))
    epochs = int(config.get("epochs", 50))
    use_scaler = bool(config.get("scaler", True))
    target = config.get("target", TARGET_DEFAULT)
    batch_size = 64

    d = load_tabular(data_dir, target=target, scaler=use_scaler)
    X = torch.from_numpy(d["X_train"]).float()
    # Se estandariza el target con la media/desv de TRAIN para estabilizar el entrenamiento
    y_mean, y_std = float(d["y_train"].mean()), float(d["y_train"].std()) or 1.0
    y = torch.from_numpy((d["y_train"] - y_mean) / y_std).float().unsqueeze(1)

    model = _build(X.shape[1], hidden)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    # Reanudar desde checkpoint si existe
    ckpt_path = os.path.join(ckpt_dir, "ckpt.pt")
    start_epoch = 0
    if os.path.exists(ckpt_path):
        state = torch.load(ckpt_path, map_location="cpu")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        start_epoch = int(state["epoch"])
        print(f"resumiendo desde epoca {start_epoch}", flush=True)

    n = X.shape[0]
    for epoch in range(start_epoch, epochs):
        model.train()
        # El orden de los lotes depende de seed+epoch: reanudar da lo mismo que no interrumpir
        g = torch.Generator().manual_seed(seed + epoch)
        perm = torch.randperm(n, generator=g)
        total = 0.0
        for i in range(0, n, batch_size):
            idx = perm[i : i + batch_size]
            opt.zero_grad()
            loss = loss_fn(model(X[idx]), y[idx])
            loss.backward()
            opt.step()
            total += float(loss.item()) * len(idx)
        epoch_loss = total / n

        done = epoch + 1
        if done % CKPT_EVERY_EPOCHS == 0:
            _save_ckpt(ckpt_path, model, opt, done)
        if progress_cb:
            progress_cb(done, epochs, epoch_loss)

    def to_real(p):
        return p * y_std + y_mean

    rmse_val, r2_val = _rmse_r2(d["y_val"], to_real(_predict(model, d["X_val"])))
    rmse_test, r2_test = _rmse_r2(d["y_test"], to_real(_predict(model, d["X_test"])))
    metrics = {
        "rmse_val": round(rmse_val, 6),
        "r2_val": round(r2_val, 6),
        "rmse_test": round(rmse_test, 6),
        "r2_test": round(r2_test, 6),
        "train_seconds": round(time.time() - t0, 3),
    }

    bundle = {
        "state_dict": model.state_dict(),
        "hidden_layers": hidden,
        "features": d["feature_names"],
        "y_mean": y_mean,
        "y_std": y_std,
    }
    atomic_write(os.path.join(out_dir, "model.pt"), lambda tmp: torch.save(bundle, tmp))
    atomic_write_json(os.path.join(out_dir, "metrics.json"), metrics)
    return metrics


def _demo(check: bool) -> int:
    from pipelines.make_fake_data import generate

    cfg = {"hidden_layers": [32], "learning_rate": 0.01, "epochs": 20, "scaler": True}
    with tempfile.TemporaryDirectory() as tmp:
        data = os.path.join(tmp, "data")
        generate(data)
        m1 = run(cfg, SEED, data, os.path.join(tmp, "o1"), os.path.join(tmp, "c1"))
        print(m1)
        if not check:
            return 0
        m2 = run(cfg, SEED, data, os.path.join(tmp, "o2"), os.path.join(tmp, "c2"))
        # Prueba de reanudacion: 10 epocas, "caida", y continuar hasta 20
        cfg_half = dict(cfg, epochs=10)
        run(cfg_half, SEED, data, os.path.join(tmp, "o3"), os.path.join(tmp, "c3"))
        m3 = run(cfg, SEED, data, os.path.join(tmp, "o3b"), os.path.join(tmp, "c3"))
        strip = lambda m: {k: v for k, v in m.items() if k != "train_seconds"}
        same = strip(m1) == strip(m2)
        resumed = strip(m1) == strip(m3)
        print("DETERMINISTA OK" if same else f"NO DETERMINISTA: {strip(m1)} != {strip(m2)}")
        print("REANUDACION OK" if resumed else f"REANUDACION DISTINTA: {strip(m1)} != {strip(m3)}")
        return 0 if (same and resumed) else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    if args.demo:
        sys.exit(_demo(args.check))
    ap.print_help()