import importlib
import importlib.metadata as meta
import shutil
import sys


def check(label: str, ok: bool, detail: str = "") -> None:
    if not ok:
        print(f"FAIL {label}: {detail}")
        sys.exit(1)
    print(f"OK   {label} ({detail})" if detail else f"OK   {label}")


def main() -> None:
    py_ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    check("Python 3.11", sys.version_info[:2] == (3, 11), py_ver)

    exact_pkgs = {
        "grpcio": "1.62.1",
        "protobuf": "4.25.3",
        "numpy": "1.26.4",
        "pandas": "2.2.2",
        "scikit-learn": "1.4.2",
        "flask": "3.0.3",
        "pytest": "8.1.1",
    }
    for pkg, expected in exact_pkgs.items():
        try:
            ver = meta.version(pkg)
        except meta.PackageNotFoundError:
            ver = "no instalado"
        check(pkg, ver == expected, ver)

    try:
        torch_ver = meta.version("torch")
    except meta.PackageNotFoundError:
        torch_ver = "no instalado"
    check("torch", torch_ver.startswith("2.2.2"), torch_ver)

    docker_path = shutil.which("docker")
    check("docker en PATH", docker_path is not None, docker_path or "no encontrado")

    try:
        importlib.import_module("shared.pipelines_pb2")
        pb2_ok = True
    except Exception as exc:
        pb2_ok = False
        print(f"Error importando shared.pipelines_pb2: {exc}")
    check("shared.pipelines_pb2", pb2_ok)

    print("TODO OK")


if __name__ == "__main__":
    main()
