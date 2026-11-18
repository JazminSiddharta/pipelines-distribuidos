"""Genera objetos.csv desde las anotaciones de nuScenes mini."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from pyquaternion import Quaternion
from nuscenes.nuscenes import NuScenes


def category_group(category):
    if category.startswith("vehicle."):
        return "vehiculo"
    if category.startswith("human.pedestrian."):
        return "peaton"
    return "otros"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataroot", default="nuscenes")
    parser.add_argument("--out", default="data")
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "split.json").open(encoding="utf-8-sig") as f:
        split = json.load(f)

    scenes = [name for group in split.values() for name in group]
    if len(scenes) != 10 or len(set(scenes)) != 10:
        raise ValueError("El split debe contener 10 escenas sin repeticiones")

    nusc = NuScenes(
        version="v1.0-mini",
        dataroot=args.dataroot,
        verbose=True,
    )
    if set(scenes) != {scene["name"] for scene in nusc.scene}:
        raise ValueError("El split no coincide con las escenas del dataset")

    rows = []
    for scene in sorted(nusc.scene, key=lambda item: item["name"]):
        token = scene["first_sample_token"]
        while token:
            sample = nusc.get("sample", token)
            lidar = nusc.get("sample_data", sample["data"]["LIDAR_TOP"])
            pose = nusc.get("ego_pose", lidar["ego_pose_token"])
            calibration = nusc.get(
                "calibrated_sensor", lidar["calibrated_sensor_token"]
            )

            for ann_token in sample["anns"]:
                ann = nusc.get("sample_annotation", ann_token)

                # Centro del objeto: global -> vehiculo -> LIDAR_TOP.
                center = np.asarray(ann["translation"], dtype=float)
                center = Quaternion(pose["rotation"]).inverse.rotate(
                    center - np.asarray(pose["translation"])
                )
                center = Quaternion(calibration["rotation"]).inverse.rotate(
                    center - np.asarray(calibration["translation"])
                )
                distance = float(np.linalg.norm(center[:2]))

                velocity = np.asarray(nusc.box_velocity(ann_token))
                speed = (
                    float(np.linalg.norm(velocity))
                    if np.isfinite(velocity).all()
                    else np.nan
                )
                width, length, height = ann["size"]
                rows.append({
                    "annotation_token": ann_token,
                    "sample_token": sample["token"],
                    "scene": scene["name"],
                    "category_group": category_group(ann["category_name"]),
                    "width": width,
                    "length": length,
                    "height": height,
                    "distance": distance,
                    "visibility": int(ann["visibility_token"]),
                    "num_lidar_pts": ann["num_lidar_pts"],
                    "num_radar_pts": ann["num_radar_pts"],
                    "speed": speed,
                })
            token = sample["next"]

    df = pd.DataFrame(rows)
    if df["annotation_token"].duplicated().any():
        raise ValueError("Hay anotaciones duplicadas")

    target = out / "objetos.csv"
    temporary = out / "objetos.csv.tmp"
    df.to_csv(temporary, index=False)
    temporary.replace(target)

    print(f"\nTABLA OK: {len(df)} objetos, {df['scene'].nunique()} escenas")
    print(df.groupby("category_group").size().to_string())
    print(f"Velocidades no disponibles: {df['speed'].isna().sum()}")
    print(f"Archivo: {target}")


if __name__ == "__main__":
    main()
