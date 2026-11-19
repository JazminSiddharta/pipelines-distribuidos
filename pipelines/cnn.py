"""Pipeline CNN (PyTorch CPU): clasifica recortes 64x64 en vehiculo/peaton/otros."""
import argparse
import json
import os
import sys
import tempfile
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn

from pipelines.common import atomic_write, atomic_write_json, seed_everything
from shared.constants import CATEGORY_GROUPS, CKPT_EVERY_EPOCHS, SEED

N_CLASSES = len(CATEGORY_GROUPS)  # 3


def load_crops(data_dir: str, image_size: int) -> dict:
    """Carga recortes.npy y los parte por escena segun split.json."""
    imgs = np.load(os.path.join(data_dir, "recortes.npy"))  # (N, 64, 64, 3) uint8
    meta = pd.read_csv(os.path.join(data_dir, "recortes_meta.csv"))
    with open(os.path.join(data_dir, "split.json"), encoding="utf-8") as f:
        split = json.load(f)

    idx_all = meta["crop_index"].to_numpy()
    labels = meta["label"].to_numpy()
    out = {}
    for name in ("train", "val", "test"):
        rows = np.where(meta["scene"].isin(split[name]).to_numpy())[0]
        x = torch.from_numpy(imgs[idx_all[rows]]).permute(0, 3, 1, 2).float() / 255.0
        if image_size != x.shape[-1]:
            x = F.interpolate(x, size=(image_size, image_size), mode="area")
        out[name] = (x.contiguous(), torch.from_numpy(labels[rows]).long())
    if len(out["train"][0]) == 0:
        raise ValueError("El conjunto de entrenamiento quedo vacio")
    return out


def _build(filters: int, conv_layers: int) -> nn.Sequential:
    layers, prev = [], 3
    for _ in range(conv_layers):
        layers += [nn.Conv2d(prev, filters, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2)]
        prev = filters
    layers += [nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(filters, N_CLASSES)]
    return nn.Sequential(*layers)


def _predict(model, x: torch.Tensor, batch: int = 256) -> np.ndarray:
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(x), batch):
            preds.append(model(x[i : i + batch]).argmax(1))
    return torch.cat(preds).numpy() if preds else np.array([], dtype=int)


def _acc_and_cm(y: torch.Tensor, pred: np.ndarray):
    y = y.numpy()
    cm = np.zeros((N_CLASSES, N_CLASSES), dtype=int)
    for t, p in zip(y, pred):
        cm[t, p] += 1  # fila = clase real, columna = prediccion
    acc = float((y == pred).mean()) if len(y) else 0.0
    return acc, cm.tolist()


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

    filters = int(config.get("filters", 8))
    lr = float(config.get("learning_rate", 0.001))
    epochs = int(config.get("epochs", 15))
    image_size = int(config.get("image_size", 32))
    conv_layers = int(config.get("conv_layers", 2))
    batch_size = 64
    if image_size not in (32, 64):
        raise ValueError(f"image_size invalido: {image_size}")

    d = load_crops(data_dir, image_size)
    X, y = d["train"]

    model = _build(filters, conv_layers)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()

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
        g = torch.Generator().manual_seed(seed + epoch)  # reanudar = no interrumpir
        perm = torch.randperm(n, generator=g)
        total = 0.0
        for i in range(0, n, batch_size):
            idx = perm[i : i + batch_size]
            opt.zero_grad()
            loss = loss_fn(model(X[idx]), y[idx])
            loss.backward()
            opt.step()
            total += float(loss.item()) * len(idx)
        done = epoch + 1
        if done % CKPT_EVERY_EPOCHS == 0:
            _save_ckpt(ckpt_path, model, opt, done)
        if progress_cb:
            progress_cb(done, epochs, total / n)

    acc_val, _ = _acc_and_cm(d["val"][1], _predict(model, d["val"][0]))
    acc_test, cm_test = _acc_and_cm(d["test"][1], _predict(model, d["test"][0]))
    metrics = {
        "acc_val": round(acc_val, 6),
        "acc_test": round(acc_test, 6),
        "confusion_matrix_test": cm_test,
        "train_seconds": round(time.time() - t0, 3),
    }

    bundle = {"state_dict": model.state_dict(), "filters": filters,
              "conv_layers": conv_layers, "image_size": image_size,
              "classes": CATEGORY_GROUPS}
    atomic_write(os.path.join(out_dir, "model.pt"), lambda tmp: torch.save(bundle, tmp))
    atomic_write_json(os.path.join(out_dir, "metrics.json"), metrics)
    return metrics


def _fake_crops(data_dir: str, seed: int = SEED, per_scene: int = 20) -> None:
    """Recortes sinteticos: cada clase tiene un color dominante distinto."""
    from pipelines.make_fake_data import SPLIT

    rng = np.random.default_rng(seed)
    os.makedirs(data_dir, exist_ok=True)
    rows, imgs = [], []
    for scenes in SPLIT.values():
        for scene in scenes:
            for _ in range(per_scene):
                lab = int(rng.integers(0, N_CLASSES))
                img = rng.integers(0, 80, (64, 64, 3))
                img[..., lab] += 120
                imgs.append(img.astype(np.uint8))
                rows.append({"crop_index": len(imgs) - 1, "scene": scene,
                             "category_group": CATEGORY_GROUPS[lab], "label": lab})
    np.save(os.path.join(data_dir, "recortes.npy"), np.stack(imgs))
    pd.DataFrame(rows).to_csv(os.path.join(data_dir, "recortes_meta.csv"), index=False)
    with open(os.path.join(data_dir, "split.json"), "w", encoding="utf-8") as f:
        json.dump(SPLIT, f)


def _demo(check: bool) -> int:
    cfg = {"filters": 4, "learning_rate": 0.01, "epochs": 4, "image_size": 32, "conv_layers": 2}
    with tempfile.TemporaryDirectory() as tmp:
        data = os.path.join(tmp, "data")
        _fake_crops(data)
        m1 = run(cfg, SEED, data, os.path.join(tmp, "o1"), os.path.join(tmp, "c1"))
        print(m1)
        if not check:
            return 0
        m2 = run(cfg, SEED, data, os.path.join(tmp, "o2"), os.path.join(tmp, "c2"))
        run(dict(cfg, epochs=2), SEED, data, os.path.join(tmp, "o3"), os.path.join(tmp, "c3"))
        m3 = run(cfg, SEED, data, os.path.join(tmp, "o3b"), os.path.join(tmp, "c3"))
        strip = lambda m: {k: v for k, v in m.items() if k != "train_seconds"}
        same, resumed = strip(m1) == strip(m2), strip(m1) == strip(m3)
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