"""CLI del sistema de pipelines distribuidos (esqueleto F0).

Uso (desde la raiz del repo, con el entorno activo):
    python -m client.cli submit --file shared/examples/request_lineal_grid.json
    python -m client.cli status --job-id job_xxx
    python -m client.cli result --job-id job_xxx
    python -m client.cli list [--request-id req_xxx] [--state DONE]
    python -m client.cli best --request-id req_xxx
    python -m client.cli wait --request-id req_xxx
    python -m client.cli summary

En F0 cada comando solo imprime TODO. En F1 se conecta al coordinador por gRPC.
"""
import argparse
import json
import sys


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="client.cli", description="Cliente del coordinador de pipelines")
    parser.add_argument("--addr", default=None, help="Direccion del coordinador (por defecto COORDINATOR_ADDR o localhost:50051)")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("submit", help="Envia una peticion desde un archivo JSON")
    p.add_argument("--file", required=True)

    p = sub.add_parser("status", help="Estado de un trabajo")
    p.add_argument("--job-id", required=True)

    p = sub.add_parser("result", help="Metricas y ruta del modelo de un trabajo")
    p.add_argument("--job-id", required=True)

    p = sub.add_parser("list", help="Lista trabajos")
    p.add_argument("--request-id", default="")
    p.add_argument("--state", default="")

    p = sub.add_parser("best", help="Mejor resultado de un grid")
    p.add_argument("--request-id", required=True)

    p = sub.add_parser("wait", help="Espera a que termine una peticion")
    p.add_argument("--request-id", required=True)

    sub.add_parser("summary", help="Conteo por estado, reasignados y duplicados")
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    print(json.dumps({"command": args.command, "status": "TODO"}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
