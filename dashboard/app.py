"""Dashboard en tiempo real (Flask + Server-Sent Events).

Uso (desde la raiz del repo, con el entorno activo):
    python -m dashboard.app --source fake        # eventos inventados
    python -m dashboard.app --source grpc        # coordinador real (COORDINATOR_ADDR)

Rutas:
    /               pagina
    /stream         Server-Sent Events: manda el estado completo en cada cambio
    /api/snapshot   estado actual en JSON
"""
import argparse
import json
import os
import queue
import threading
import time
from collections import deque

from dotenv import load_dotenv
from flask import Flask, Response, jsonify, render_template

from dashboard.source import FakeSource, GrpcSource

MAX_EVENTS = 500     # bitacora con filtros en la pagina
PUSH_EVERY_S = 1.0      # aunque no haya eventos, se manda el estado (contadores del polling)
PING_EVERY_S = 15.0     # comentario SSE para que la conexion no se cierre


class Hub:
    """Junta el estado de la fuente con los ultimos eventos y lo reparte a
    todos los navegadores conectados."""

    def __init__(self, source):
        self.source = source
        self.events = deque(maxlen=MAX_EVENTS)
        self.clients = set()
        self.lock = threading.Lock()

    def start(self):
        self.source.start(self._on_event)
        threading.Thread(target=self._ticker, daemon=True, name="hub-ticker").start()

    def _on_event(self, ev: dict):
        with self.lock:
            self.events.appendleft(ev)
        self._broadcast()

    def _ticker(self):
        while True:
            time.sleep(PUSH_EVERY_S)
            self._broadcast()

    def payload(self) -> dict:
        state = self.source.get_state()
        with self.lock:
            state["events"] = list(self.events)
        state["source"] = self.source.name
        return state

    def _broadcast(self):
        data = json.dumps(self.payload())
        with self.lock:
            clients = list(self.clients)
        for q in clients:
            try:
                q.put_nowait(data)
            except queue.Full:
                pass  # navegador lento: se salta este mensaje, el siguiente trae todo

    def subscribe(self) -> queue.Queue:
        q = queue.Queue(maxsize=50)
        with self.lock:
            self.clients.add(q)
        return q

    def unsubscribe(self, q: queue.Queue):
        with self.lock:
            self.clients.discard(q)


def create_app(source) -> Flask:
    app = Flask(__name__)
    hub = Hub(source)
    hub.start()

    @app.get("/")
    def index():
        return render_template("index.html")

    @app.get("/api/snapshot")
    def api_snapshot():
        return jsonify(hub.payload())

    @app.get("/stream")
    def stream():
        q = hub.subscribe()

        def gen():
            try:
                yield f"data: {json.dumps(hub.payload())}\n\n"
                while True:
                    try:
                        yield f"data: {q.get(timeout=PING_EVERY_S)}\n\n"
                    except queue.Empty:
                        yield ": ping\n\n"
            finally:
                hub.unsubscribe(q)

        return Response(gen(), mimetype="text/event-stream",
                        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    return app


def main(argv=None):
    load_dotenv()
    parser = argparse.ArgumentParser(prog="dashboard.app")
    parser.add_argument("--source", choices=["fake", "grpc"], default="fake")
    parser.add_argument("--addr", default=os.getenv("COORDINATOR_ADDR", "localhost:50051"))
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args(argv)

    source = FakeSource() if args.source == "fake" else GrpcSource(args.addr)
    app = create_app(source)
    extra = "" if args.source == "fake" else f", coordinador {args.addr}"
    print(f"Dashboard en http://localhost:{args.port} (fuente: {args.source}{extra})", flush=True)
    app.run(host=args.host, port=args.port, threaded=True, debug=False, use_reloader=False)


if __name__ == "__main__":
    main()
