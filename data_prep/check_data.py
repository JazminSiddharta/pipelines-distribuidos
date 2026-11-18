"""Valida tablas, recortes y particion por escenas."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from shared.constants import CATEGORY_GROUPS, IMAGE_SIZE_STORED

EXPECTED_SPLIT = {
    "train": [
        "scene-0061", "scene-0103", "scene-0553",
        "scene-0655", "scene-0757", "scene-0796",
    ],
    "val": ["scene-0916", "scene-1077"],
    "test": ["scene-1094", "scene-1100"],
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data")
    args = parser.parse_args()
    root = Path(args.data_dir)

    with (root / "split.json").open(encoding="utf-8-sig") as f:
        split = json.load(f)
    require(split == EXPECTED_SPLIT, "El split difiere del acordado")
    scenes = [scene for group in split.values() for scene in group]
    require(len(scenes) == len(set(scenes)), "Hay traslapes entre splits")

    table = pd.read_csv(root / "objetos.csv")
    meta = pd.read_csv(root / "recortes_meta.csv")
    crops = np.load(root / "recortes.npy", mmap_mode="r", allow_pickle=False)

    numeric = [
        "width", "length", "height", "distance", "visibility",
        "num_lidar_pts", "num_radar_pts",
    ]
    required = [
        "annotation_token", "sample_token", "scene", "category_group",
        "speed",
    ] + numeric
    require(set(required).issubset(table.columns), "Faltan columnas en objetos.csv")
    require(len(table) > 0, "La tabla esta vacia")
    require(not table["annotation_token"].duplicated().any(),
            "Anotaciones duplicadas en objetos.csv")
    require(not table[required].drop(columns="speed").isna().any().any(),
            "Hay campos obligatorios vacios")
    require(set(table["scene"]) == set(scenes), "Escenas incompletas o desconocidas")
    require(set(table["category_group"]).issubset(CATEGORY_GROUPS),
            "Categorias desconocidas")
    require(np.isfinite(table[numeric].to_numpy(dtype=float)).all(),
            "Valores numericos invalidos")
    require((table[["width", "length", "height"]] > 0).all().all(),
            "Dimensiones no positivas")
    require((table[["distance", "num_lidar_pts", "num_radar_pts"]] >= 0).all().all(),
            "Distancias o puntos negativos")
    require(table["visibility"].isin([1, 2, 3, 4]).all(), "Visibilidad invalida")
    for column in ["num_lidar_pts", "num_radar_pts"]:
        require((table[column] % 1 == 0).all(), f"{column} no es entero")
    speed = table["speed"].dropna().to_numpy(dtype=float)
    require(np.isfinite(speed).all() and (speed >= 0).all(),
            "Velocidades invalidas")

    meta_columns = [
        "crop_index", "annotation_token", "sample_token",
        "scene", "category_group", "label", "camera",
        "xmin", "ymin", "xmax", "ymax",
    ]
    require(set(meta_columns).issubset(meta.columns), "Faltan metadatos")
    require(not meta[meta_columns].isna().any().any(), "Metadatos vacios")
    require(crops.ndim == 4, "recortes.npy debe tener cuatro dimensiones")
    require(crops.shape[1:] == (IMAGE_SIZE_STORED, IMAGE_SIZE_STORED, 3),
            "Tamano o canales incorrectos")
    require(crops.dtype == np.uint8, "El tipo debe ser uint8")
    require(len(crops) == len(meta) > 0, "Cantidad de recortes y metadatos distinta")
    require(np.array_equal(meta["crop_index"].to_numpy(), np.arange(len(meta))),
            "Indices de recortes desordenados")
    require(not meta["annotation_token"].duplicated().any(),
            "Recortes duplicados")
    require(meta["camera"].eq("CAM_FRONT").all(), "Camara incorrecta")
    require((meta["xmax"] - meta["xmin"] >= 8).all()
            and (meta["ymax"] - meta["ymin"] >= 8).all(),
            "Recortes menores de 8 px")
    require((meta[["xmin", "ymin"]] >= 0).all().all(),
            "Coordenadas negativas")

    lookup = table.set_index("annotation_token")
    require(meta["annotation_token"].isin(lookup.index).all(),
            "Recortes sin anotacion en objetos.csv")
    expected = lookup.loc[meta["annotation_token"]].reset_index()
    for column in ["sample_token", "scene", "category_group"]:
        require(np.array_equal(meta[column].to_numpy(), expected[column].to_numpy()),
                f"Metadatos no coinciden: {column}")
    labels = meta["category_group"].map(
        {name: index for index, name in enumerate(CATEGORY_GROUPS)}
    )
    require(labels.notna().all() and np.array_equal(labels, meta["label"]),
            "Etiquetas incorrectas")

    print(f"Objetos: {len(table)}")
    print(f"Recortes: {len(crops)}; forma: {crops.shape}; tipo: {crops.dtype}")
    print(f"Velocidades no disponibles: {table['speed'].isna().sum()}")
    for name, scene_names in split.items():
        subset = meta[meta["scene"].isin(scene_names)]
        require(len(subset) > 0, f"Split sin recortes: {name}")
        counts = subset["category_group"].value_counts().reindex(
            CATEGORY_GROUPS, fill_value=0
        )
        print(f"{name}: {len(subset)} recortes; clases: {counts.to_dict()}")
        missing = counts[counts == 0].index.tolist()
        if missing:
            print(f"OBSERVACION: {name} sin ejemplos de {missing}")

    print("DATOS OK")


if __name__ == "__main__":
    main()
