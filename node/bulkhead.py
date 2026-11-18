"""Patrón Bulkhead (mamparo) del nodo (dueño: Enrique).

Limita cuántos trabajos corren a la vez en este nodo:
  - por tipo de modelo: BULKHEAD = {"lineal": 4, "mlp": 2, "cnn": 1}
  - en total:           NODE_MAX_TOTAL = 4

Funciona como un semáforo con contador por tipo más uno global, pero sin
bloquear: try_acquire() dice sí/no al instante y free_slots() reporta cuántos
lugares quedan, que es justo lo que el nodo manda en PullJob
(free_lineal, free_mlp, free_cnn). Así el coordinador solo le asigna lo que
cabe y una CNN nunca comparte nodo con otra CNN (evita quedarse sin RAM).
"""

import threading

from shared.constants import BULKHEAD, NODE_MAX_TOTAL


class Bulkhead:
    def __init__(self, limits=None, max_total=NODE_MAX_TOTAL):
        self._limits = dict(BULKHEAD if limits is None else limits)
        self._max_total = max_total
        self._used = {tipo: 0 for tipo in self._limits}
        self._lock = threading.Lock()

    def _check_tipo(self, model_type):
        if model_type not in self._limits:
            raise ValueError(f"tipo de modelo no soportado: {model_type!r}")

    def try_acquire(self, model_type):
        """Ocupa un lugar para model_type. Devuelve False si no cabe."""
        self._check_tipo(model_type)
        with self._lock:
            if self._used[model_type] >= self._limits[model_type]:
                return False
            if sum(self._used.values()) >= self._max_total:
                return False
            self._used[model_type] += 1
            return True

    def release(self, model_type):
        """Libera el lugar que ocupó un trabajo de model_type."""
        self._check_tipo(model_type)
        with self._lock:
            if self._used[model_type] <= 0:
                raise RuntimeError(f"release sin acquire para {model_type!r}")
            self._used[model_type] -= 1

    def free_slots(self):
        """Lugares libres por tipo, ya recortados por el límite total del nodo."""
        with self._lock:
            libres_total = self._max_total - sum(self._used.values())
            return {
                tipo: max(0, min(self._limits[tipo] - self._used[tipo], libres_total))
                for tipo in self._limits
            }

    def running(self):
        """Cuántos trabajos hay corriendo ahora por tipo."""
        with self._lock:
            return dict(self._used)


if __name__ == "__main__":
    b = Bulkhead()
    assert b.free_slots() == {"lineal": 4, "mlp": 2, "cnn": 1}
    assert b.try_acquire("cnn") and not b.try_acquire("cnn")
    assert b.free_slots() == {"lineal": 3, "mlp": 2, "cnn": 0}
    b.release("cnn")
    print("bulkhead OK")
