"""Pruebas rápidas de las utilidades de tests/chaos.py (no necesitan Docker)."""

import pytest

from tests.chaos import ESCENARIOS, main, revisar_resultados


def test_resultados_completos_y_sin_temporales():
    lineas = ["job_a/", "job_b", ""]
    assert revisar_resultados(lineas, ["job_a", "job_b"]) == (2, [], [])


def test_detecta_faltantes():
    encontrados, faltantes, temporales = revisar_resultados(["job_a"], ["job_a", "job_b"])
    assert (encontrados, faltantes, temporales) == (1, ["job_b"], [])


def test_detecta_temporales_residuales():
    lineas = ["job_a", "job_b.tmp-node2-1"]
    _, faltantes, temporales = revisar_resultados(lineas, ["job_a", "job_b"])
    assert faltantes == ["job_b"]
    assert temporales == ["job_b.tmp-node2-1"]


def test_ignora_resultados_de_otras_peticiones():
    assert revisar_resultados(["job_a", "job_x"], ["job_a"]) == (1, [], [])


def test_escenarios_disponibles():
    assert set(ESCENARIOS) == {"nodo", "coordinador", "lento", "repetido"}


def test_escenario_invalido_sale_con_error():
    with pytest.raises(SystemExit):
        main(["inventado"])
