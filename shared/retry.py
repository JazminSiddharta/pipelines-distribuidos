"""Retry con backoff exponencial y full jitter (dueño: Enrique).

Uso (cliente, nodo, dashboard):

    from shared.retry import call_with_retry
    resp = call_with_retry(stub.PullJob, request, timeout=RPC_DEADLINE_S)
    # o con lambda:
    resp = call_with_retry(lambda: stub.PullJob(request, timeout=RPC_DEADLINE_S))

    # o como decorador:
    @retry
    def registrar(stub, node_id): ...

Solo reintenta errores transitorios de gRPC (UNAVAILABLE y DEADLINE_EXCEEDED).
Cualquier otro error (INVALID_ARGUMENT, NOT_FOUND, excepciones normales de
Python) se lanza de inmediato, sin reintentar.

RETRY_MAX es el número TOTAL de intentos (5 = 1 intento + 4 reintentos).
Espera antes del reintento n (n = 1, 2, ...):
    uniforme(0, min(RETRY_CAP_S, RETRY_BASE_S * RETRY_FACTOR ** (n - 1)))
Con los valores de constants.py los topes son 0.5, 1, 2, 4 s (máx. 8 s).
"""

import functools
import logging
import random
import time

import grpc

from shared.constants import RETRY_BASE_S, RETRY_CAP_S, RETRY_FACTOR, RETRY_MAX

log = logging.getLogger(__name__)

RETRYABLE_CODES = frozenset(
    {grpc.StatusCode.UNAVAILABLE, grpc.StatusCode.DEADLINE_EXCEEDED}
)


def backoff_delay(retry_number, base=RETRY_BASE_S, factor=RETRY_FACTOR,
                  cap=RETRY_CAP_S, rng=random):
    """Segundos a esperar antes del reintento número `retry_number` (empieza en 1).

    Full jitter: valor aleatorio entre 0 y el tope exponencial, para que varios
    nodos que fallaron al mismo tiempo no reintenten todos a la vez.
    """
    tope = min(cap, base * factor ** (retry_number - 1))
    return rng.uniform(0, tope)


def is_retryable(error):
    """True si el error es un RpcError transitorio (UNAVAILABLE / DEADLINE_EXCEEDED)."""
    if not isinstance(error, grpc.RpcError):
        return False
    code = getattr(error, "code", None)
    if not callable(code):
        return False
    try:
        return code() in RETRYABLE_CODES
    except Exception:
        return False


def _nombre(fn):
    """Nombre legible para logs: 'PullJob' en vez de <grpc._channel..._MultiCallable>."""
    metodo = getattr(fn, "_method", None)  # stubs gRPC: b"/pipelines.v1.Coordinator/PullJob"
    if isinstance(metodo, bytes):
        metodo = metodo.decode("utf-8", errors="replace")
    if isinstance(metodo, str) and metodo:
        return metodo.rsplit("/", 1)[-1]
    return getattr(fn, "__name__", None) or type(fn).__name__


def call_with_retry(fn, *args, max_attempts=RETRY_MAX, sleep=None,
                    rng=random, on_retry=None, **kwargs):
    """Llama fn(*args, **kwargs) y reintenta ante errores gRPC transitorios.

    Devuelve lo que regrese fn. Si se agotan los intentos, relanza el último
    error para que quien llama decida qué hacer (p. ej. el agente sigue en su
    bucle y vuelve a intentar en el siguiente ciclo).

    on_retry(intento, error, espera) es opcional, útil para logs o pruebas.
    """
    if max_attempts < 1:
        raise ValueError("max_attempts debe ser >= 1")
    if sleep is None:
        sleep = time.sleep

    nombre = _nombre(fn)
    for intento in range(1, max_attempts + 1):
        try:
            return fn(*args, **kwargs)
        except Exception as error:
            if not is_retryable(error) or intento == max_attempts:
                raise
            espera = backoff_delay(intento, rng=rng)
            log.warning(
                "%s falló (%s), intento %d/%d; reintento en %.2f s",
                nombre, error.code().name, intento, max_attempts, espera,
            )
            if on_retry is not None:
                on_retry(intento, error, espera)
            sleep(espera)


def retry(fn=None, **opciones):
    """Decorador: @retry o @retry(max_attempts=3)."""
    def decorar(func):
        @functools.wraps(func)
        def envuelta(*args, **kwargs):
            return call_with_retry(func, *args, **opciones, **kwargs)
        return envuelta

    if fn is not None:
        return decorar(fn)
    return decorar


if __name__ == "__main__":
    # Autoprueba rápida: python -m shared.retry
    class _Falla(grpc.RpcError):
        def __init__(self, codigo):
            self._codigo = codigo

        def code(self):
            return self._codigo

    llamadas = []

    def _inestable():
        llamadas.append(1)
        if len(llamadas) < 3:
            raise _Falla(grpc.StatusCode.UNAVAILABLE)
        return "listo"

    assert call_with_retry(_inestable, sleep=lambda s: None) == "listo"
    assert len(llamadas) == 3
    print("retry OK")
