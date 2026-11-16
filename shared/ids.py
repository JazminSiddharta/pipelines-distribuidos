import hashlib
import json


def make_job_id(model_type: str, config: dict, data_version: str, seed: int) -> str:
    payload = json.dumps(
        {
            "model_type": model_type,
            "config": config,
            "data_version": data_version,
            "seed": seed,
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return "job_" + hashlib.sha256(payload).hexdigest()[:16]


def make_request_id(job_ids: list[str]) -> str:
    payload = ",".join(sorted(job_ids)).encode("utf-8")
    return "req_" + hashlib.sha256(payload).hexdigest()[:12]


if __name__ == "__main__":
    j1 = make_job_id("lineal", {"regularizer": "ridge", "alpha": 1.0}, "nuscenes-mini-v1.0-split-v1", 42)
    j2 = make_job_id("lineal", {"alpha": 1.0, "regularizer": "ridge"}, "nuscenes-mini-v1.0-split-v1", 42)
    assert j1 == j2 and j1.startswith("job_") and len(j1) == 20
    r1 = make_request_id([j1, "job_0000000000000000"])
    r2 = make_request_id(["job_0000000000000000", j2])
    assert r1 == r2 and r1.startswith("req_") and len(r1) == 16
    print("ids OK")
