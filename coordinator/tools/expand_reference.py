import json
from pathlib import Path

from coordinator.grid import expand_configs
from shared.constants import DATA_VERSION
from shared.ids import make_job_id


def main() -> None:
    data = json.loads(Path("shared/reference_set.json").read_text(encoding="utf-8"))
    seed = int(data["seed"])

    counts = {}
    all_job_ids = []

    for model_type in ("lineal", "mlp", "cnn"):
        spec = data[model_type]
        configs = expand_configs(spec["base_config"], True, spec["grid"])
        counts[model_type] = len(configs)
        for cfg in configs:
            all_job_ids.append(make_job_id(model_type, cfg, DATA_VERSION, seed))

    print(f"Desglose: lineal={counts['lineal']}, mlp={counts['mlp']}, cnn={counts['cnn']}")
    assert counts["lineal"] == 8 and counts["mlp"] == 18 and counts["cnn"] == 8
    assert len(all_job_ids) == 34 and len(set(all_job_ids)) == 34
    print("34 TRABAJOS OK")


if __name__ == "__main__":
    main()
