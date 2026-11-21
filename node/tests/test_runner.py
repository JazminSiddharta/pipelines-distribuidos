"""Pruebas de node/runner.py con un pipeline falso (no necesita datos ni torch)."""

import json
import os
import threading

import pytest

from node.runner import JobCancelled, run_job


def pipeline_falso(epochs=3, falla=False, cancelar_en=None, evento=None):
    """Imita la interfaz run() de la Sección 7.4."""

    def run(config, seed, data_dir, out_dir, ckpt_dir, progress_cb=None):
        for epoch in range(1, epochs + 1):
            if cancelar_en == epoch and evento is not None:
                evento.set()
            if progress_cb:
                progress_cb(epoch, epochs, 1.0 / epoch)
        if falla:
            raise RuntimeError("pipeline roto")
        metrics = {"rmse_val": 4.2, "train_seconds": 0.01}
        with open(os.path.join(out_dir, "metrics.json"), "w") as f:
            json.dump(metrics, f)
        with open(os.path.join(out_dir, "model.joblib"), "w") as f:
            f.write("modelo")
        return metrics

    return lambda _tipo: run


def correr(tmp_path, attempt=1, node_id="local1", **kw):
    return run_job(
        "job_abc", "lineal", {"alpha": 1.0}, 42, attempt,
        node_id=node_id,
        data_dir=str(tmp_path / "data"),
        results_dir=str(tmp_path / "results"),
        checkpoint_dir=str(tmp_path / "checkpoints"),
        **kw,
    )


def carpetas(tmp_path):
    return sorted(os.listdir(tmp_path / "results"))


def test_publica_resultado_atomico(tmp_path):
    progreso = []
    r = correr(tmp_path, pipeline_loader=pipeline_falso(),
               progress_cb=lambda e, t, l: progreso.append(e))
    assert not r["duplicate"]
    assert r["metrics"]["rmse_val"] == 4.2
    assert r["model_path"].endswith("model.joblib")
    assert carpetas(tmp_path) == ["job_abc"]  # sin .tmp- residual
    assert progreso == [1, 2, 3]
    assert (tmp_path / "checkpoints" / "job_abc").is_dir()


def test_no_reentrena_si_ya_existe(tmp_path):
    correr(tmp_path, pipeline_loader=pipeline_falso())

    def no_deberia_correr(_tipo):
        raise AssertionError("no debió volver a entrenar")

    r = correr(tmp_path, attempt=2, node_id="node2", pipeline_loader=no_deberia_correr)
    assert r["duplicate"]
    assert carpetas(tmp_path) == ["job_abc"]


def test_si_otro_nodo_gana_no_sobrescribe(tmp_path):
    def run(config, seed, data_dir, out_dir, ckpt_dir, progress_cb=None):
        # mientras este nodo entrena, otro publica su resultado
        ganador = tmp_path / "results" / "job_abc"
        ganador.mkdir()
        (ganador / "metrics.json").write_text(json.dumps({"rmse_val": 1.0}))
        (ganador / "marca.txt").write_text("ganador")
        with open(os.path.join(out_dir, "metrics.json"), "w") as f:
            json.dump({"rmse_val": 9.9}, f)
        return {"rmse_val": 9.9}

    r = correr(tmp_path, pipeline_loader=lambda _t: run)
    assert r["duplicate"]
    assert r["metrics"]["rmse_val"] == 1.0
    assert (tmp_path / "results" / "job_abc" / "marca.txt").exists()
    assert carpetas(tmp_path) == ["job_abc"]


def test_falla_limpia_temporal(tmp_path):
    with pytest.raises(RuntimeError):
        correr(tmp_path, pipeline_loader=pipeline_falso(falla=True))
    assert carpetas(tmp_path) == []


def test_cancelacion_aborta_y_limpia(tmp_path):
    evento = threading.Event()
    with pytest.raises(JobCancelled):
        correr(tmp_path, cancel_event=evento,
               pipeline_loader=pipeline_falso(epochs=5, cancelar_en=2, evento=evento))
    assert carpetas(tmp_path) == []


def test_simulate_slow_cancelado_reporta_resultado_tardio(tmp_path):
    """T5: si el coordinador reasigna mientras el nodo lento espera, el
    resultado ya existe: se publica y se marca late=True para reportarlo."""
    evento = threading.Event()
    threading.Timer(0.2, evento.set).start()
    r = correr(tmp_path, cancel_event=evento, simulate_slow=30,
               pipeline_loader=pipeline_falso())
    assert r["late"] is True
    assert r["metrics"]["rmse_val"] == 4.2
    assert carpetas(tmp_path) == ["job_abc"]  # un solo resultado, sin .tmp-


def test_simulate_slow_sin_cancelacion_no_es_tardio(tmp_path):
    r = correr(tmp_path, simulate_slow=0.05, pipeline_loader=pipeline_falso())
    assert r["late"] is False


def test_log_resumiendo_desde_epoca(tmp_path, caplog):
    """T7: con ckpt.pt previo, el nodo registra desde qué época retoma."""
    ckpt = tmp_path / "checkpoints" / "job_abc"
    ckpt.mkdir(parents=True)
    (ckpt / "ckpt.pt").write_text("fake")

    def run(config, seed, data_dir, out_dir, ckpt_dir, progress_cb=None):
        for epoch in (5, 6):  # el pipeline ya retomó desde la época 4
            progress_cb(epoch, 6, 0.1)
        with open(os.path.join(out_dir, "metrics.json"), "w") as f:
            json.dump({}, f)
        return {}

    with caplog.at_level("INFO", logger="node.runner"):
        correr(tmp_path, attempt=2, node_id="node3", pipeline_loader=lambda _t: run)
    texto = caplog.text
    assert "checkpoint encontrado" in texto
    assert "job_abc: resumiendo desde epoca 4 de 6 (intento 2, nodo node3)" in texto
    assert texto.count("resumiendo desde epoca") == 1


def test_sin_checkpoint_no_dice_resumiendo(tmp_path, caplog):
    with caplog.at_level("INFO", logger="node.runner"):
        correr(tmp_path, pipeline_loader=pipeline_falso())
    assert "resumiendo" not in caplog.text


def test_temporal_usa_nodo_e_intento(tmp_path):
    vistos = []

    def run(config, seed, data_dir, out_dir, ckpt_dir, progress_cb=None):
        vistos.append(os.path.basename(out_dir))
        with open(os.path.join(out_dir, "metrics.json"), "w") as f:
            json.dump({}, f)
        return {}

    correr(tmp_path, attempt=3, node_id="node2", pipeline_loader=lambda _t: run)
    assert vistos == ["job_abc.tmp-node2-3"]


def test_cancelacion_en_la_ultima_epoca_es_resultado_tardio(tmp_path):
    """Lineal (1 época) o cualquier modelo cancelado justo al terminar: el
    modelo ya existe, así que no se tira; se reporta como tardío."""
    evento = threading.Event()
    r = correr(tmp_path, cancel_event=evento,
               pipeline_loader=pipeline_falso(epochs=3, cancelar_en=3, evento=evento))
    assert r["late"] is True
    assert carpetas(tmp_path) == ["job_abc"]


def test_limpia_temporales_huerfanas_de_un_nodo_muerto(tmp_path):
    """T3 con docker kill: node2 murió sin limpiar su .tmp-; al publicar el
    resultado final, el nodo que lo retomó borra esa basura."""
    resultados = tmp_path / "results"
    huerfana = resultados / "job_abc.tmp-node2-1"
    huerfana.mkdir(parents=True)
    (huerfana / "a_medias.txt").write_text("x")
    otra = resultados / "job_otro.tmp-node2-1"  # de otro trabajo: no se toca
    otra.mkdir()

    correr(tmp_path, attempt=2, node_id="node1", pipeline_loader=pipeline_falso())
    assert carpetas(tmp_path) == ["job_abc", "job_otro.tmp-node2-1"]


def test_limpia_temporales_si_el_resultado_ya_existia(tmp_path):
    correr(tmp_path, pipeline_loader=pipeline_falso())
    (tmp_path / "results" / "job_abc.tmp-node4-2").mkdir()
    r = correr(tmp_path, attempt=3, node_id="node3",
               pipeline_loader=lambda _t: (_ for _ in ()).throw(AssertionError("no re-entrenar")))
    assert r["duplicate"]
    assert carpetas(tmp_path) == ["job_abc"]


def test_nodo_tardio_no_borra_la_temporal_del_relevo(tmp_path):
    """Bug real visto en T5: el nodo lento (intento 1) publicó tarde y borró la
    carpeta donde el relevo (intento 2) seguía entrenando."""
    del_relevo = tmp_path / "results" / "job_abc.tmp-chaos-relevo-2"
    del_relevo.mkdir(parents=True)
    correr(tmp_path, attempt=1, node_id="chaos-lento", pipeline_loader=pipeline_falso())
    assert carpetas(tmp_path) == ["job_abc", "job_abc.tmp-chaos-relevo-2"]


def test_intento_con_guiones_en_el_node_id():
    from node.runner import _intento_de
    assert _intento_de("job_a.tmp-chaos-lento-3", "job_a.tmp-") == 3
    assert _intento_de("job_a.tmp-raro", "job_a.tmp-") is None


# ------------------------------------------------ ejecución en proceso hijo
import multiprocessing
import time as _time

MODULO_FALSO = "node.tests.pipeline_falso"


def correr_en_proceso(tmp_path, config, **kw):
    return run_job(
        "job_proc", "lineal", config, 42, kw.pop("attempt", 1),
        node_id="node1",
        data_dir=str(tmp_path / "data"),
        results_dir=str(tmp_path / "results"),
        checkpoint_dir=str(tmp_path / "checkpoints"),
        pipeline_module=MODULO_FALSO,
        **kw,
    )


def test_proceso_hijo_entrena_y_publica(tmp_path):
    progreso = []
    r = correr_en_proceso(tmp_path, {"epochs": 2},
                          progress_cb=lambda e, t, l: progreso.append(e))
    assert r["metrics"]["rmse_val"] == 3.3
    assert r["metrics"]["pid"] != os.getpid()  # de verdad corrió en otro proceso
    assert progreso == [1, 2]
    assert carpetas(tmp_path) == ["job_proc"]
    assert multiprocessing.active_children() == []


def test_cancelar_mata_el_proceso_a_mitad_de_epoca(tmp_path):
    """Lo que vio Ángeles: un Lasso de ~100 s cancelado seguía comiendo CPU.
    Ahora se mata el proceso aunque esté dentro de una época larga."""
    evento = threading.Event()
    threading.Timer(0.5, evento.set).start()
    inicio = _time.time()
    with pytest.raises(JobCancelled):
        correr_en_proceso(tmp_path, {"epochs": 1, "dormir_s": 60}, cancel_event=evento)
    assert _time.time() - inicio < 15  # no esperó los 60 s
    assert multiprocessing.active_children() == []  # el hijo ya no existe
    assert carpetas(tmp_path) == []  # sin .tmp- de basura


def test_error_del_pipeline_en_el_hijo(tmp_path):
    with pytest.raises(RuntimeError, match="pipeline roto a propósito"):
        correr_en_proceso(tmp_path, {"fallar": True})
    assert carpetas(tmp_path) == []
    assert multiprocessing.active_children() == []


def test_hijo_que_muere_sin_resultado(tmp_path):
    """Como un OOM-kill de Docker: el proceso desaparece sin avisar."""
    with pytest.raises(RuntimeError, match="código 3"):
        correr_en_proceso(tmp_path, {"salir": 3})
    assert carpetas(tmp_path) == []
