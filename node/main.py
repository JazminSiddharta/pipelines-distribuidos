"""Punto de entrada del nodo: python -m node.main (dueño: Enrique).

Variables de entorno (Sección 7.2; en local se leen también de .env):
  COORDINATOR_ADDR  localhost:50051 (local) / coordinator:50051 (Docker)
  NODE_ID           local1 (local) / node1..node4 (Docker)
  DATA_DIR          ./data          (Docker: /data, solo lectura)
  RESULTS_DIR       ./results       (Docker: /results)
  CHECKPOINT_DIR    ./checkpoints   (Docker: /checkpoints)
  SIMULATE_SLOW     0               segundos extra antes de reportar (prueba T5)
  FAKE_MODE         0               lo leen los pipelines, el nodo no lo toca
  NODE_READY_FILE   /tmp/node_ready lo revisa el HEALTHCHECK de Docker

Modos:
  python -m node.main                 nodo real (gRPC)
  python -m node.main --stub          solo crea NODE_READY_FILE y espera
                                      (para que Itzel pruebe Docker sin coordinador)
  python -m node.main --print-config  imprime la configuración y sale
"""

import argparse
import logging
import os
import signal
import sys
import threading

DEFAULTS = {
    "COORDINATOR_ADDR": "localhost:50051",
    "NODE_ID": "local1",
    "DATA_DIR": "./data",
    "RESULTS_DIR": "./results",
    "CHECKPOINT_DIR": "./checkpoints",
    "SIMULATE_SLOW": "0",
    "FAKE_MODE": "0",
    "NODE_READY_FILE": "/tmp/node_ready",
}


def load_settings(env=None):
    """Lee la configuración del entorno (con defaults en un solo lugar)."""
    if env is None:
        try:
            from dotenv import load_dotenv
            load_dotenv()  # .env local; no pisa variables ya definidas (Docker)
        except ImportError:
            pass
        env = os.environ
    s = {clave: env.get(clave, valor) for clave, valor in DEFAULTS.items()}
    s["SIMULATE_SLOW"] = float(s["SIMULATE_SLOW"] or 0)
    return s


def _preparar_ready(ruta):
    """Borra un node_ready viejo para que el healthcheck no mienta."""
    if ruta and os.path.exists(ruta):
        os.remove(ruta)


def run_stub(settings, stop_event):
    ruta = settings["NODE_READY_FILE"]
    carpeta = os.path.dirname(ruta)
    if carpeta:
        os.makedirs(carpeta, exist_ok=True)
    with open(ruta, "w", encoding="utf-8") as f:
        f.write(settings["NODE_ID"])
    logging.info("STUB: %s creado; esperando (Ctrl+C para salir)", ruta)
    while not stop_event.wait(1):  # wait con timeout: Ctrl+C funciona en Windows
        pass
    if os.path.exists(ruta):
        os.remove(ruta)


def run_node(settings, stop_event):
    import grpc

    from node.agent import NodeAgent
    from shared import pipelines_pb2_grpc as pb2_grpc

    channel = grpc.insecure_channel(settings["COORDINATOR_ADDR"])
    agent = NodeAgent(
        pb2_grpc.CoordinatorStub(channel),
        node_id=settings["NODE_ID"],
        data_dir=settings["DATA_DIR"],
        results_dir=settings["RESULTS_DIR"],
        checkpoint_dir=settings["CHECKPOINT_DIR"],
        ready_file=settings["NODE_READY_FILE"],
        simulate_slow=settings["SIMULATE_SLOW"],
    )
    agent.stop_event = stop_event
    try:
        agent.run_forever()
    finally:
        agent.stop()
        channel.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description="Agente de nodo (gRPC)")
    parser.add_argument("--stub", action="store_true",
                        help="solo crea NODE_READY_FILE y espera")
    parser.add_argument("--print-config", action="store_true",
                        help="imprime la configuración y sale")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(threadName)s] %(message)s",
    )
    settings = load_settings()

    if args.print_config:
        for clave in DEFAULTS:
            print(f"{clave}={settings[clave]}")
        return 0

    logging.info("Iniciando nodo %s -> %s", settings["NODE_ID"],
                 settings["COORDINATOR_ADDR"])
    _preparar_ready(settings["NODE_READY_FILE"])

    stop_event = threading.Event()

    def detener(signum, _frame):
        logging.info("Señal %s recibida; deteniendo nodo", signum)
        stop_event.set()

    signal.signal(signal.SIGINT, detener)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, detener)  # docker stop

    if args.stub:
        run_stub(settings, stop_event)
    else:
        run_node(settings, stop_event)
    logging.info("Nodo %s detenido", settings["NODE_ID"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
