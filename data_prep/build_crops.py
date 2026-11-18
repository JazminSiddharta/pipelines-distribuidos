"""Genera recortes RGB de CAM_FRONT y sus metadatos."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from nuscenes.nuscenes import NuScenes
from nuscenes.utils.geometry_utils import view_points
from pyquaternion import Quaternion
from shapely.geometry import MultiPoint, box as image_rectangle

from shared.constants import CATEGORY_GROUPS, IMAGE_SIZE_STORED


def project_bbox(nusc, annotation_token, pose, calibration, width, height):
    bbox = nusc.get_box(annotation_token)

    # Global -> vehiculo -> camara.
    bbox.translate(-np.asarray(pose["translation"]))
    bbox.rotate(Quaternion(pose["rotation"]).inverse)
    bbox.translate(-np.asarray(calibration["translation"]))
    bbox.rotate(Quaternion(calibration["rotation"]).inverse)

    corners = bbox.corners()
    corners = corners[:, corners[2] > 0]
    if corners.shape[1] < 3:
        return None

    points = view_points(
        corners,
        np.asarray(calibration["camera_intrinsic"]),
        normalize=True,
    )[:2].T
    if not np.isfinite(points).all():
        return None

    intersection = MultiPoint(points).convex_hull.intersection(
        image_rectangle(0, 0, width, height)
    )
    if intersection.is_empty or intersection.area <= 0:
        return None

    left, top, right, bottom = intersection.bounds
    if right - left < 8 or bottom - top < 8:
        return None

    return (
        max(0, int(np.floor(left))),
        max(0, int(np.floor(top))),
        min(width, int(np.ceil(right))),
        min(height, int(np.ceil(bottom))),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataroot", default="nuscenes")
    parser.add_argument("--out", default="data")
    args = parser.parse_args()

    out = Path(args.out)
    table = pd.read_csv(out / "objetos.csv")
    if table["annotation_token"].duplicated().any():
        raise ValueError("objetos.csv contiene anotaciones duplicadas")
    if not set(table["category_group"]).issubset(CATEGORY_GROUPS):
        raise ValueError("Hay categorias desconocidas")

    nusc = NuScenes(
        version="v1.0-mini", dataroot=args.dataroot, verbose=False
    )
    crops, metadata = [], []
    groups = list(table.groupby("sample_token", sort=True))

    for count, (sample_token, objects) in enumerate(groups, start=1):
        sample = nusc.get("sample", sample_token)
        camera = nusc.get("sample_data", sample["data"]["CAM_FRONT"])
        pose = nusc.get("ego_pose", camera["ego_pose_token"])
        calibration = nusc.get(
            "calibrated_sensor", camera["calibrated_sensor_token"]
        )
        image_path = Path(args.dataroot) / camera["filename"]

        with Image.open(image_path) as source:
            image = source.convert("RGB")
            width, height = image.size
            for row in objects.sort_values("annotation_token").itertuples():
                coords = project_bbox(
                    nusc, row.annotation_token, pose, calibration,
                    width, height,
                )
                if coords is None:
                    continue

                crop = image.crop(coords).resize(
                    (IMAGE_SIZE_STORED, IMAGE_SIZE_STORED),
                    Image.Resampling.BILINEAR,
                )
                index = len(crops)
                crops.append(np.asarray(crop, dtype=np.uint8))
                metadata.append({
                    "crop_index": index,
                    "annotation_token": row.annotation_token,
                    "sample_token": sample_token,
                    "scene": row.scene,
                    "category_group": row.category_group,
                    "label": CATEGORY_GROUPS.index(row.category_group),
                    "camera": "CAM_FRONT",
                    "filename": camera["filename"],
                    "xmin": coords[0],
                    "ymin": coords[1],
                    "xmax": coords[2],
                    "ymax": coords[3],
                })

        if count % 50 == 0 or count == len(groups):
            print(f"Imagenes: {count}/{len(groups)}; recortes: {len(crops)}")

    if not crops:
        raise ValueError("No se generaron recortes")

    array = np.stack(crops)
    meta = pd.DataFrame(metadata)

    # Usar un archivo abierto evita que numpy agregue otra extension.
    with (out / "recortes.npy.tmp").open("wb") as f:
        np.save(f, array, allow_pickle=False)
    meta.to_csv(out / "recortes_meta.csv.tmp", index=False)

    (out / "recortes.npy.tmp").replace(out / "recortes.npy")
    (out / "recortes_meta.csv.tmp").replace(out / "recortes_meta.csv")

    print(f"\nRECORTES OK: forma={array.shape}; tipo={array.dtype}")
    print(meta.groupby(["scene", "category_group"]).size().to_string())
    print("Etiquetas:", dict(enumerate(CATEGORY_GROUPS)))


if __name__ == "__main__":
    main()
