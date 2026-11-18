"""Genera datos sinteticos con el mismo esquema que los datos reales de Angeles.

Uso: python -m pipelines.make_fake_data [--out data] [--force]
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

from shared.constants import SEED

SPLIT = {
    "train": ["scene-0061", "scene-0103", "scene-0553", "scene-0655", "scene-0757", "scene-0796"],
    "val": ["scene-0916", "scene-1077"],
    "test": ["scene-1094", "scene-1100"],
}
SIZES = {  # (ancho, largo, alto) medios por categoria
    "vehiculo": (1.9, 4.5, 1.7),
    "peaton": (0.7, 0.7, 1.75),
    "otros": (1.0, 1.5, 1.2),
}


def generate(data_dir: str, seed: int = SEED, rows_per_scene: int = 60, force: bool = False) -> None:
    csv_path = os.path.join(data_dir, "objetos.csv")
    if os.path.exists(csv_path) and not force:
        raise FileExistsError(f"{csv_path} ya existe. Usa --force para sobreescribir.")
    os.makedirs(data_dir, exist_ok=True)

    rng = np.random.default_rng(seed)
    rows = []
    for scenes in SPLIT.values():
        for scene in scenes:
            for _ in range(rows_per_scene):
                cat = rng.choice(list(SIZES), p=[0.6, 0.25, 0.15])
                w, l, h = (np.array(SIZES[cat]) * rng.uniform(0.85, 1.15, 3))
                dist = rng.uniform(3, 60)
                vis = int(rng.integers(1, 5))
                lidar = 2500 * (w * h) / dist**1.3 * (0.4 + 0.2 * vis) + rng.normal(0, 3)
                rows.append({
                    "scene": scene, "category_group": cat,
                    "width": round(w, 3), "length": round(l, 3), "height": round(h, 3),
                    "distance": round(dist, 3), "visibility": vis,
                    "num_lidar_pts": max(0, int(round(lidar))),
                    "num_radar_pts": int(rng.integers(0, 5)),
                    "speed": round(abs(rng.normal(3, 2)), 3),
                })
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    with open(os.path.join(data_dir, "split.json"), "w", encoding="utf-8") as f:
        json.dump(SPLIT, f, indent=2)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    generate(a.out, force=a.force)
    print(f"Datos falsos generados en {a.out}/")