"""Pruebas de shared/retry.py. Correr con: python -m pytest shared/tests -q"""

import random

import grpc
import pytest

from shared.constants import RETRY_BASE_S, RETRY_CAP_S, RETRY_MAX
from shared.retry import backoff_delay, call_with_retry, is_retryable, retry


class FakeRpcError(grpc.RpcError):
    def __init__(self, code):
        super().__init__(code.name)
        self._code = code

    def code(self):
        return self._code


def no_sleep(_segundos):
    pass


class Inestable:
    """Falla `fallas` veces con el código indicado y luego responde."""

    def __init__(self, fallas, code=grpc.StatusCode.UNAVAILABLE):
        self.fallas = fallas
        self.code = code
        self.llamadas = 0

    def __call__(self, *args, **kwargs):
        self.llamadas += 1
        if self.llamadas <= self.fallas:
            raise FakeRpcError(self.code)
        return ("ok", args, kwargs)


def test_exito_a_la_primera_no_reintenta():
    fn = Inestable(0)
    assert call_with_retry(fn, sleep=no_sleep)[0] == "ok"
    assert fn.llamadas == 1


def test_reintenta_unavailable_y_luego_responde():
    fn = Inestable(2)
    assert call_with_retry(fn, sleep=no_sleep)[0] == "ok"
    assert fn.llamadas == 3


def test_reintenta_deadline_exceeded():
    fn = Inestable(1, grpc.StatusCode.DEADLINE_EXCEEDED)
    assert call_with_retry(fn, sleep=no_sleep)[0] == "ok"
    assert fn.llamadas == 2


def test_pasa_argumentos_al_rpc():
    fn = Inestable(1)
    _, args, kwargs = call_with_retry(fn, "req", timeout=5, sleep=no_sleep)
    assert args == ("req",)
    assert kwargs == {"timeout": 5}


def test_error_no_transitorio_se_lanza_sin_reintentar():
    fn = Inestable(1, grpc.StatusCode.INVALID_ARGUMENT)
    with pytest.raises(FakeRpcError):
        call_with_retry(fn, sleep=no_sleep)
    assert fn.llamadas == 1


def test_excepcion_normal_no_se_reintenta():
    llamadas = []

    def roto():
        llamadas.append(1)
        raise ValueError("bug")

    with pytest.raises(ValueError):
        call_with_retry(roto, sleep=no_sleep)
    assert len(llamadas) == 1


def test_se_rinde_tras_retry_max_intentos():
    fn = Inestable(100)
    esperas = []
    with pytest.raises(FakeRpcError):
        call_with_retry(fn, sleep=esperas.append)
    assert fn.llamadas == RETRY_MAX
    assert len(esperas) == RETRY_MAX - 1


def test_esperas_con_full_jitter_dentro_de_tope():
    rng = random.Random(42)
    for n in range(1, 10):
        tope = min(RETRY_CAP_S, RETRY_BASE_S * 2.0 ** (n - 1))
        for _ in range(200):
            assert 0 <= backoff_delay(n, rng=rng) <= tope


def test_tope_maximo_es_retry_cap():
    class Maximo:
        @staticmethod
        def uniform(a, b):
            return b

    assert backoff_delay(1, rng=Maximo) == RETRY_BASE_S
    assert backoff_delay(50, rng=Maximo) == RETRY_CAP_S


def test_decorador_con_y_sin_parentesis():
    fn1 = Inestable(1)
    fn2 = Inestable(5)

    simple = retry(fn1)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr("shared.retry.time.sleep", no_sleep)
        assert simple()[0] == "ok"

    limitado = retry(max_attempts=2, sleep=no_sleep)(fn2)
    with pytest.raises(FakeRpcError):
        limitado()
    assert fn2.llamadas == 2


def test_is_retryable():
    assert is_retryable(FakeRpcError(grpc.StatusCode.UNAVAILABLE))
    assert not is_retryable(FakeRpcError(grpc.StatusCode.NOT_FOUND))
    assert not is_retryable(RuntimeError("x"))


def test_nombre_legible_de_stub_grpc():
    from shared.retry import _nombre

    class MultiCallableFalso:
        _method = b"/pipelines.v1.Coordinator/PullJob"

    def registrar():
        pass

    assert _nombre(MultiCallableFalso()) == "PullJob"
    assert _nombre(registrar) == "registrar"
