from concurrent import futures
import logging
import os
import signal
import threading

import grpc

from coordinator.db import CoordinatorDB
from coordinator.service import CoordinatorService
from shared import pipelines_pb2_grpc

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [COORDINATOR] %(levelname)s: %(message)s",
)
logger = logging.getLogger(__name__)


def _watchdog_loop(service: CoordinatorService, stop_event: threading.Event) -> None:
    while not stop_event.wait(1.0):
        try:
            events = service.run_watchdog_tick()
            for ev in events:
                logger.warning(
                    "Watchdog evento=%s node=%s job=%s",
                    ev.get("type"),
                    ev.get("node_id"),
                    ev.get("job_id"),
                )
        except Exception as exc:
            logger.error("Error en watchdog: %s", exc)


def serve() -> None:
    port = os.getenv("COORDINATOR_PORT", "50051")
    db = CoordinatorDB()
    recovered = db.recover_on_startup()
    if recovered:
        logger.info("Recuperados %d trabajos RUNNING -> PENDING tras reinicio", recovered)

    service = CoordinatorService(db)
    stop_event = threading.Event()

    watchdog = threading.Thread(
        target=_watchdog_loop, args=(service, stop_event), daemon=True
    )
    watchdog.start()

    server = grpc.server(futures.ThreadPoolExecutor(max_workers=16))
    pipelines_pb2_grpc.add_CoordinatorServicer_to_server(service, server)
    server.add_insecure_port(f"[::]:{port}")
    server.start()
    logger.info("Coordinador gRPC escuchando en puerto %s", port)

    def _handle_sig(signum, frame):
        stop_event.set()

    signal.signal(signal.SIGINT, _handle_sig)
    signal.signal(signal.SIGTERM, _handle_sig)

    try:
        while not stop_event.is_set():
            stop_event.wait(0.5)
    finally:
        logger.info("Apagando Coordinador gRPC...")
        service.shutdown()
        server.stop(grace=2).wait()
        watchdog.join(timeout=2)
        db.close()


if __name__ == "__main__":
    serve()
