"""Utilidades compartidas por los tres pipelines."""
import json
import os
import random

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from shared.constants import CATEGORY_GROUPS, SEED, TARGET_DEFAULT

NUM_FEATURES = ["width", "length", "height", "distance", "visibility"]
CAT_FEATURES = [f"cat_{c}" for c in CATEGORY_GROUPS]
FEATURE_NAMES = NUM_FEATURES + CAT_FEATURES  # 5 numericas + 3 one-hot = 8
REQUIRED_COLUMNS = ["scene", "category_group"] + NUM_FEATURES


def seed_everything(seed: int = SEED) -> None:
    """Fija todas las fuentes de aleatoriedad para resultados reproducibles."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.set_num_threads(1)
    except ImportError:
        pass


def atomic_write(path: str, writer) -> None:
    """Escribe en path.tmp y renombra al terminar.

    writer es una funcion que recibe la ruta temporal y escribe ahi.
    Asi nadie lee nunca un archivo a medias.
    """
    tmp = f"{path}.tmp"
    writer(tmp)
    os.replace(tmp, path)


def atomic_write_json(path: str, obj) -> None:
    def _w(tmp):
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=2)

    atomic_write(path, _w)


def load_tabular(data_dir: str, target: str = TARGET_DEFAULT, scaler: bool = True) -> dict:
    """Carga objetos.csv y lo parte por escena segun split.json.

    - Descarta filas con target o features nulos.
    - Convierte category_group a one-hot con columnas fijas.
    - Ajusta el StandardScaler SOLO con train (evita fuga de datos).
    """
    df = pd.read_csv(os.path.join(data_dir, "objetos.csv"))
    with open(os.path.join(data_dir, "split.json"), encoding="utf-8") as f:
        split = json.load(f)

    missing = [c for c in REQUIRED_COLUMNS + [target] if c not in df.columns]
    if missing:
        raise ValueError(f"Faltan columnas en objetos.csv: {missing}")

    df = df.dropna(subset=[target] + NUM_FEATURES + ["category_group"]).copy()

    unknown = set(df["category_group"]) - set(CATEGORY_GROUPS)
    if unknown:
        raise ValueError(f"category_group desconocido: {sorted(unknown)}")
    for c in CATEGORY_GROUPS:
        df[f"cat_{c}"] = (df["category_group"] == c).astype(float)

    parts = {}
    for name in ("train", "val", "test"):
        sub = df[df["scene"].isin(split[name])]
        parts[name] = (sub[FEATURE_NAMES].to_numpy(dtype=float), sub[target].to_numpy(dtype=float))
    if len(parts["train"][0]) == 0:
        raise ValueError("El conjunto de entrenamiento quedo vacio")

    sc = None
    if scaler:
        n_num = len(NUM_FEATURES)
        sc = StandardScaler().fit(parts["train"][0][:, :n_num])  # solo train
        for name in parts:
            X, y = parts[name]
            if len(X):
                X[:, :n_num] = sc.transform(X[:, :n_num])  # solo las numericas

    return {
        "X_train": parts["train"][0], "y_train": parts["train"][1],
        "X_val": parts["val"][0], "y_val": parts["val"][1],
        "X_test": parts["test"][0], "y_test": parts["test"][1],
        "feature_names": FEATURE_NAMES,
        "scaler": sc,
    }