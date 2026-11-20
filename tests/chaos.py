"""Pruebas de caos en Docker (dueño: Enrique). Reciclado de tests/chaos.py de Invernodo.

Cada escenario arranca desde cero (docker compose down -v), provoca una falla
real sobre los contenedores y al final imprime PASA / FALLA por cada criterio.

Uso (desde la raíz del repo, con Docker Desktop abierto y el entorno activo):
    python -m tests.chaos nodo          # T4 + T3: docker kill node2 con un trabajo en curso
    python -m tests.chaos coordinador   # T6 + T3: docker compose restart coordinator a mitad
    python -m tests.chaos lento         # T5: nodo lento, reasignación por timeout y resultado tardío descartado
    python -m tests.chaos repetido      # T2 + T3: reenviar la misma petición no duplica nada

Opciones:
    --file RUTA     petición a enviar (se puede repetir). Por defecto el grid lineal;
                    para T4 oficial: --file shared/examples/request_cnn_single.json
    --limite SEG    tiempo máximo de espera (por defecto 900)
    --no-build      no reconstruir la imagen del nodo antes de empezar

Importante: borra el estado de Docker (volúmenes results, checkpoints y coord_state).
"""

import argparse
import json
import os
import subprocess
import sys
import time

import grpc

from shared import pipelines_pb2 as pb
from shared import pipelines_pb2_grpc as rpc
from shared.constants import RPC_DEADLINE_S
from shared.retry import call_with_retry

ADDR = os.getenv("CHAOS_COORDINATOR_ADDR", "127.0.0.1:50051")
COMPOSE = ["docker", "compose"]
POR_DEFECTO = ["shared/examples/request_lineal_grid.json"]
NODO_LENTO = "chaos-lento"


# --------------------------------------------------------------- utilidades
def compose(*args, capture=False, check=True, env=None):
    entorno = dict(os.environ, **(env or {}))
    return subprocess.run(COMPOSE + list(args), check=check, text=True,
                          capture_output=capture, env=entorno)


def esperar(condicion, descripcion, limite_s, cada_s=1.0):
    inicio = time.time()
    while time.time() - inicio < limite_s:
        try:
            valor = condicion()
            if valor:
                return valor
        except Exception:
            pass  # el coordinador puede estar arrancando o reiniciándose
        time.sleep(cada_s)
    sys.exit(f"FALLO: se agotó el tiempo esperando {descripcion}")


def revisar_resultados(lineas, job_ids):
    """Cuenta carpetas en /results: devuelve (encontradas, faltantes, temporales)."""
    nombres = {l.strip().rstrip("/") for l in lineas if l.strip()}
    temporales = sorted(n for n in nombres if ".tmp-" in n)
    finales = {n for n in nombres if n.startswith("job_") and ".tmp-" not in n}
    faltantes = sorted(set(job_ids) - finales)
    return len(finales & set(job_ids)), faltantes, temporales


class Coordinador:
    def __init__(self, addr=ADDR):
        self.channel = grpc.insecure_channel(addr)
        self.stub = rpc.CoordinatorStub(self.channel)

    def _rpc(self, metodo, req):
        return call_with_retry(getattr(self.stub, metodo), req, timeout=RPC_DEADLINE_S)

    def enviar(self, ruta):
        with open(ruta, encoding="utf-8-sig") as f:
            req = json.load(f)
        msg = pb.SubmitRequestMsg(
            model_type=req["model_type"],
            base_config_json=json.dumps(req.get("base_config", {})),
            grid_search=bool(req.get("grid_search", False)),
            grid_json=json.dumps(req.get("grid", {})),
            seed=int(req.get("seed", 42)),
            experiment_id=req.get("experiment_id", "CHAOS"),
        )
        r = self._rpc("SubmitRequest", msg)
        return r.request_id, list(r.job_ids), int(r.already_existing)

    def snapshot(self):
        s = self._rpc("GetSnapshot", pb.Empty())
        return {
            "pending": s.pending, "running": s.running, "done": s.done,
            "failed": s.failed, "reassigned": s.reassigned,
            "duplicates_discarded": s.duplicates_discarded,
            "nodos": {n.node_id: n.state for n in s.nodes},
        }

    def trabajos(self, request_id=""):
        r = self._rpc("ListJobs", pb.ListJobsRequest(request_id=request_id))
        return list(r.jobs)


def resultados_en_docker(servicio="node1"):
    salida = compose("exec", "-T", servicio, "ls", "-1", "/results",
                     capture=True, check=False).stdout
    return salida.splitlines()


# ------------------------------------------------------------- preparación
def preparar(servicios, construir=True, env=None, nodos_esperados=None):
    print("Limpiando (down -v) para empezar desde cero...")
    subprocess.run(["docker", "rm", "-f", NODO_LENTO], capture_output=True)
    compose("down", "-v")
    if construir:
        print("Construyendo imágenes (incluye tu código actual de node/)...")
        compose("build", "coordinator", "node1")
    print(f"Levantando: {' '.join(servicios)}")
    compose("up", "-d", *servicios, env=env)
    coord = Coordinador()
    esperar(coord.snapshot, "al coordinador", 120)
    esperados = nodos_esperados or [s for s in servicios if s.startswith("node")]
    if esperados:
        esperar(lambda: all(coord.snapshot()["nodos"].get(n) == "UP" for n in esperados),
                f"a que se registren {', '.join(esperados)}", 180)
    return coord


def enviar_todo(coord, archivos):
    request_ids, job_ids = [], []
    for ruta in archivos:
        rid, jids, ya = coord.enviar(ruta)
        print(f"Enviado {ruta}: {len(jids)} trabajos (request {rid}, ya existían {ya})")
        request_ids.append(rid)
        job_ids.extend(jids)
    return request_ids, job_ids


def esperar_fin(coord, job_ids, limite_s):
    print(f"Esperando a que los {len(job_ids)} trabajos terminen...")
    inicio, ultimo = time.time(), 0.0
    objetivo = set(job_ids)
    while time.time() - inicio < limite_s:
        try:
            jobs = [j for j in coord.trabajos() if j.job_id in objetivo]
            s = coord.snapshot()
        except Exception:
            time.sleep(2)
            continue
        estados = [j.state for j in jobs]
        if time.time() - ultimo > 10:
            print(f"  done={estados.count('DONE')} running={estados.count('RUNNING')} "
                  f"pending={estados.count('PENDING')} failed={estados.count('FAILED')} "
                  f"reassigned={s['reassigned']} descartados={s['duplicates_discarded']} "
                  f"nodos={s['nodos']}")
            ultimo = time.time()
        if len(jobs) == len(objetivo) and all(e in ("DONE", "FAILED") for e in estados):
            return
        time.sleep(1)
    print("AVISO: se agotó el tiempo; se revisa lo que haya")


def checks_comunes(coord, job_ids, servicio_vivo="node1"):
    objetivo = set(job_ids)
    jobs = [j for j in coord.trabajos() if j.job_id in objetivo]
    s = coord.snapshot()
    encontrados, faltantes, temporales = revisar_resultados(
        resultados_en_docker(servicio_vivo), job_ids)
    total = len(objetivo)
    return jobs, s, {
        f"{total} trabajos en DONE": sum(j.state == "DONE" for j in jobs) == total,
        "0 trabajos FAILED": all(j.state != "FAILED" for j in jobs),
        f"T3: {total} carpetas de resultado (una por job_id)": encontrados == total and not faltantes,
        "T3: cero carpetas .tmp- residuales": not temporales,
    }


# --------------------------------------------------------------- escenarios
def escenario_nodo(args):
    coord = preparar(["coordinator", "node1", "node2"], not args.no_build)
    inicio = time.time()
    _, job_ids = enviar_todo(coord, args.file)

    print("Esperando que node2 tenga un trabajo RUNNING para matarlo en ese instante...")

    def victima_en_curso():
        for j in coord.trabajos():
            if j.state == "RUNNING" and j.node_id == "node2":
                return j.job_id

    victima = esperar(victima_en_curso, "un trabajo corriendo en node2", 180, cada_s=0.1)
    compose("kill", "node2")
    print(f"node2 muerto (docker kill) con {victima} en curso")

    esperar_fin(coord, job_ids, args.limite)
    jobs, s, checks = checks_comunes(coord, job_ids)
    v = next((j for j in jobs if j.job_id == victima), None)
    checks["T4: node2 detectado como DOWN"] = s["nodos"].get("node2") == "DOWN"
    checks["T4: reassigned >= 1"] = s["reassigned"] >= 1
    checks["T4: el trabajo de node2 se retomó (attempts >= 2)"] = bool(v) and v.attempts >= 2
    return inicio, s, checks, (
        "Si solo falla 'attempts >= 2', node2 alcanzó a terminar antes de morir: corre otra vez.")


def escenario_coordinador(args):
    coord = preparar(["coordinator", "node1", "node2"], not args.no_build)
    inicio = time.time()
    _, job_ids = enviar_todo(coord, args.file)

    esperar(lambda: any(j.state in ("RUNNING", "DONE") for j in coord.trabajos()),
            "que empiece al menos un trabajo", 120, cada_s=0.5)
    antes = coord.snapshot()
    print(f"Reiniciando el coordinador (done={antes['done']}, running={antes['running']})...")
    compose("restart", "coordinator")
    esperar(coord.snapshot, "a que el coordinador vuelva", 120)
    despues = coord.snapshot()
    print(f"Tras el reinicio: done={despues['done']} pending={despues['pending']}")

    esperar_fin(coord, job_ids, args.limite)
    jobs, s, checks = checks_comunes(coord, job_ids)
    checks["T6: no se perdió ningún DONE con el reinicio"] = despues["done"] >= antes["done"]
    checks["T6: node1 y node2 siguen UP (re-registro)"] = (
        s["nodos"].get("node1") == "UP" and s["nodos"].get("node2") == "UP")
    return inicio, s, checks, ""


def escenario_lento(args):
    archivos = args.file if args.file != POR_DEFECTO else ["shared/examples/request_lineal_single.json"]
    # TIMEOUT_SCALE=0.1 acorta el timeout si el coordinador lo soporta; si no, son 60 s (lineal).
    coord = preparar(["coordinator"], not args.no_build, env={"TIMEOUT_SCALE": "0.1"})
    print(f"Levantando el nodo lento '{NODO_LENTO}' (SIMULATE_SLOW=200)...")
    compose("run", "-d", "--no-deps", "--name", NODO_LENTO,
            "-e", "SIMULATE_SLOW=200", "-e", f"NODE_ID={NODO_LENTO}", "node2")
    esperar(lambda: coord.snapshot()["nodos"].get(NODO_LENTO) == "UP",
            "a que se registre el nodo lento", 180)
    inicio = time.time()
    _, job_ids = enviar_todo(coord, archivos)
    esperar(lambda: any(j.node_id == NODO_LENTO and j.state == "RUNNING" for j in coord.trabajos()),
            "que el nodo lento tome el trabajo", 120, cada_s=0.2)
    print("El nodo lento tiene el trabajo. Levantando node1 para que lo retome tras el timeout...")
    compose("up", "-d", "node1")

    esperar_fin(coord, job_ids, args.limite)
    print("Esperando a que el nodo lento reporte tarde y el coordinador lo descarte...")
    esperar(lambda: coord.snapshot()["duplicates_discarded"] >= 1,
            "duplicates_discarded >= 1", 240, cada_s=2)
    jobs, s, checks = checks_comunes(coord, job_ids)
    checks["T5: reasignado por timeout (reassigned >= 1)"] = s["reassigned"] >= 1
    checks["T5: resultado tardío descartado (duplicates_discarded >= 1)"] = s["duplicates_discarded"] >= 1
    subprocess.run(["docker", "rm", "-f", NODO_LENTO], capture_output=True)
    return inicio, s, checks, ""


def escenario_repetido(args):
    coord = preparar(["coordinator", "node1", "node2"], not args.no_build)
    inicio = time.time()
    _, job_ids = enviar_todo(coord, args.file)
    print("Reenviando lo mismo mientras corre...")
    _, job_ids_2, _ = coord.enviar(args.file[0])
    esperar_fin(coord, job_ids, args.limite)
    print("Reenviando lo mismo con todo terminado...")
    _, job_ids_3, ya = coord.enviar(args.file[0])
    jobs, s, checks = checks_comunes(coord, job_ids)
    primero = [j for j in job_ids if j in set(job_ids_3)]
    checks["T2: mismos job_id al reenviar (SHA-256 determinista)"] = (
        set(job_ids_2) <= set(job_ids) and set(job_ids_3) <= set(job_ids))
    checks["T2: already_existing coincide con lo reenviado"] = ya == len(job_ids_3) == len(primero)
    checks["T2: DONE no crece al reenviar"] = s["done"] == len(set(job_ids))
    return inicio, s, checks, ""


ESCENARIOS = {
    "nodo": escenario_nodo,
    "coordinador": escenario_coordinador,
    "lento": escenario_lento,
    "repetido": escenario_repetido,
}


def main(argv=None):
    ap = argparse.ArgumentParser(description="Pruebas de caos en Docker")
    ap.add_argument("escenario", choices=sorted(ESCENARIOS))
    ap.add_argument("--file", action="append", help="petición JSON (se puede repetir)")
    ap.add_argument("--limite", type=float, default=900)
    ap.add_argument("--no-build", action="store_true")
    args = ap.parse_args(argv)
    args.file = args.file or list(POR_DEFECTO)

    inicio, s, checks, nota = ESCENARIOS[args.escenario](args)
    print(f"\nEscenario '{args.escenario}' en {time.time() - inicio:.0f} s | "
          f"done={s['done']} failed={s['failed']} reassigned={s['reassigned']} "
          f"descartados={s['duplicates_discarded']} nodos={s['nodos']}")
    for nombre, ok in checks.items():
        print(("PASA  " if ok else "FALLA ") + nombre)
    todo_ok = all(checks.values())
    if not todo_ok and nota:
        print(nota)
    print("CAOS OK" if todo_ok else "CAOS CON FALLAS")
    return 0 if todo_ok else 1


if __name__ == "__main__":
    sys.exit(main())
