from concurrent import futures
import logging
import os
import signal
import time

import grpc

from coordinator.db import CoordinatorDB
from coordinator.service import CoordinatorService
from shared import pipelines_pb2_grpc

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [COORDINATOR] %(levelname)s: %(message)s",
)
logger = logging.getLogger(__name__)


def serve() -> None:
    port = os.getenv("COORDINATOR_PORT", "50051")
    db = CoordinatorDB()
    recovered = db.recover_on_startup()
    if recovered:
        logger.info("Recuperados %d trabajos RUNNING -> PENDING tras reinicio", recovered)

    server = grpc.server(futures.ThreadPoolExecutor(max_workers=16))
    pipelines_pb2_grpc.add_CoordinatorServicer_to_server(CoordinatorService(db), server)
    server.add_insecure_port(f"[::]:{port}")
    server.start()
    logger.info("Coordinador gRPC escuchando en puerto %s", port)

    stop_requested = False

    def _handle_sig(signum, frame):
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGINT, _handle_sig)
    signal.signal(signal.SIGTERM, _handle_sig)

    try:
        while not stop_requested:
            time.sleep(0.5)
    finally:
        logger.info("Apagando Coordinador gRPC...")
        server.stop(grace=2).wait()
        db.close()


if __name__ == "__main__":
    serve()
