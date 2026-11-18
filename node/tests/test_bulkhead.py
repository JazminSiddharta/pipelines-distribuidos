"""Pruebas de node/bulkhead.py. Correr con: python -m pytest node/tests -q"""

import threading

import pytest

from node.bulkhead import Bulkhead


def test_lugares_iniciales():
    assert Bulkhead().free_slots() == {"lineal": 4, "mlp": 2, "cnn": 1}


def test_limite_por_tipo():
    b = Bulkhead()
    assert b.try_acquire("mlp")
    assert b.try_acquire("mlp")
    assert not b.try_acquire("mlp")
    assert b.free_slots()["mlp"] == 0


def test_solo_una_cnn_a_la_vez():
    b = Bulkhead()
    assert b.try_acquire("cnn")
    assert not b.try_acquire("cnn")
    b.release("cnn")
    assert b.try_acquire("cnn")


def test_limite_total_del_nodo():
    b = Bulkhead()
    assert b.try_acquire("cnn")
    assert b.try_acquire("mlp")
    assert b.try_acquire("mlp")
    assert b.try_acquire("lineal")
    # 4 trabajos en total: ya no cabe nada aunque queden lineales por tipo
    assert not b.try_acquire("lineal")
    assert b.free_slots() == {"lineal": 0, "mlp": 0, "cnn": 0}


def test_free_slots_recorta_por_total():
    b = Bulkhead()
    b.try_acquire("cnn")
    b.try_acquire("lineal")
    assert b.free_slots() == {"lineal": 2, "mlp": 2, "cnn": 0}


def test_release_devuelve_lugar():
    b = Bulkhead()
    for _ in range(4):
        assert b.try_acquire("lineal")
    b.release("lineal")
    assert b.free_slots()["lineal"] == 1


def test_release_sin_acquire_falla():
    with pytest.raises(RuntimeError):
        Bulkhead().release("mlp")


def test_tipo_invalido():
    with pytest.raises(ValueError):
        Bulkhead().try_acquire("svm")


def test_concurrencia_nunca_rebasa_limites():
    b = Bulkhead()
    ganadores = []
    lock = threading.Lock()

    def intentar():
        if b.try_acquire("mlp"):
            with lock:
                ganadores.append(1)

    hilos = [threading.Thread(target=intentar) for _ in range(50)]
    for h in hilos:
        h.start()
    for h in hilos:
        h.join()
    assert len(ganadores) == 2
    assert b.running()["mlp"] == 2
