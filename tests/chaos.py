"""Pruebas de caos en Docker (dueño: Enrique). Reciclado de tests/chaos.py de Invernodo.

Cada escenario arranca desde cero (docker compose down -v), provoca una falla
real sobre los contenedores y al final imprime PASA / FALLA por cada criterio.

Uso (desde la raíz del repo, con Docker Desktop abierto y el entorno activo):
    python -m tests.chaos nodo          # T4 + T3: docker kill node2 con un trabajo en curso
    python -m tests.chaos coordinador   # T6 + T3: docker compose restart coordinator a mitad
    python -m tests.chaos lento         # T5: nodo lento, reasignación por timeout y resultado tardío descartado
    python -m tests.chaos repetido      # T2 + T3: reenviar la misma petición no duplica nada
    python -m tests.chaos breaker       # T9: un nodo roto falla 3 veces -> breaker OPEN (DEGRADED)

T7 (reanudación desde checkpoint) va dentro de "nodo" cuando el trabajo de node2 es
MLP o CNN: se espera a que lleve --epocas-antes épocas, se mata node2 y se busca en el
log de node1 la línea "resumiendo desde epoca N". Para T4+T7 oficial:
    python -m tests.chaos nodo --file shared/examples/request_reference_cnn.json

Opciones:
    --file RUTA     petición a enviar (se puede repetir). Por defecto el grid lineal;
                    para T4 oficial: --file shared/examples/request_cnn_single.json
    --limite SEG    tiempo máximo de espera (por defecto 900)
    --no-build      no reconstruir la imagen del nodo antes de empezar
    --timeout-scale solo 'lento': TIMEOUT_SCALE del coordinador (por defecto 0.5)
    --epocas-antes  solo 'nodo': épocas que debe llevar un MLP/CNN antes del kill (default 2)
    --evidencia DIR guarda en DIR (UTF-8) el resultado PASA/FALLA y los logs de
                    coordinator, node1, node2 y los nodos extra de la prueba

Antes de correrlo, detén cualquier nodo local (python -m node.main): si no,
se registra en el coordinador de Docker y le roba trabajos a la prueba.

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
from shared.constants import BULKHEAD, RPC_DEADLINE_S
from shared.retry import call_with_retry

ADDR = os.getenv("CHAOS_COORDINATOR_ADDR", "127.0.0.1:50051")
COMPOSE = ["docker", "compose"]
POR_DEFECTO = ["shared/examples/request_lineal_grid.json"]
NODO_LENTO = "chaos-lento"
NODO_RELEVO = "chaos-relevo"
NODO_ROTO = "chaos-roto"
CONTENEDORES_EXTRA = (NODO_LENTO, NODO_RELEVO, NODO_ROTO)
EVIDENCIA = {"dir": None, "escenario": ""}


def _guardar(nombre, texto):
    if not EVIDENCIA["dir"]:
        return
    os.makedirs(EVIDENCIA["dir"], exist_ok=True)
    ruta = os.path.join(EVIDENCIA["dir"], f"{EVIDENCIA['escenario']}_{nombre}")
    with open(ruta, "w", encoding="utf-8", newline="\n") as f:  # LF también en Windows
        f.write(texto)
    print(f"  evidencia: {ruta}")


def logs_de(servicio=None, contenedor=None):
    if contenedor:
        r = subprocess.run(["docker", "logs", contenedor], text=True, capture_output=True,
                           encoding="utf-8", errors="replace")
    else:
        r = subprocess.run(COMPOSE + ["logs", "--no-color", "--no-log-prefix", servicio],
                           text=True, capture_output=True, encoding="utf-8", errors="replace")
    return (r.stdout or "") + (r.stderr or "")


def guardar_logs_compose(*servicios):
    for servicio in servicios:
        _guardar(f"{servicio}.log", logs_de(servicio))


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


def resultados_en_docker(servicio="node1", contenedor=None):
    if contenedor:  # contenedores de "docker compose run" (no son servicios de compose)
        cmd = ["docker", "exec", contenedor, "ls", "-1", "/results"]
        salida = subprocess.run(cmd, text=True, capture_output=True).stdout
    else:
        salida = compose("exec", "-T", servicio, "ls", "-1", "/results",
                         capture=True, check=False).stdout
    return salida.splitlines()


def quitar_extras(mostrar_logs=False):
    for nombre in CONTENEDORES_EXTRA:
        texto = logs_de(contenedor=nombre).strip()
        if not texto or "No such container" in texto:
            continue
        _guardar(f"{nombre}.log", texto + "\n")
        if mostrar_logs:
            ultimas = "\n".join(texto.splitlines()[-40:])
            print(f"\n----- últimos logs de {nombre} -----\n{ultimas}")
    subprocess.run(["docker", "rm", "-f", *CONTENEDORES_EXTRA], capture_output=True)


# ------------------------------------------------------------- preparación
def preparar(servicios, construir=True, env=None, nodos_esperados=None):
    print("Limpiando (down -v) para empezar desde cero...")
    quitar_extras()
    compose("down", "-v")
    if construir:
        print("Construyendo imágenes (incluye tu código actual de node/)...")
        compose("build", "coordinator", "node1")
    print(f"Levantando: {' '.join(servicios)}")
    compose("up", "-d", *servicios, env=env)
    coord = Coordinador()
    esperar(coord.snapshot, "al coordinador", 120)
    extranos = [n for n in coord.snapshot()["nodos"] if not n.startswith("node")]
    if extranos:
        print(f"AVISO: hay nodos fuera de Docker registrados: {extranos}. "
              "Detén tus 'python -m node.main' locales o ensuciarán la prueba.")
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


def checks_comunes(coord, job_ids, servicio_vivo="node1", contenedor=None):
    objetivo = set(job_ids)
    jobs = [j for j in coord.trabajos() if j.job_id in objetivo]
    s = coord.snapshot()
    encontrados, faltantes, temporales = revisar_resultados(
        resultados_en_docker(servicio_vivo, contenedor), job_ids)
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

    print("Esperando que node2 tenga un trabajo RUNNING para matarlo...")

    def victima_en_curso():
        en_node2 = [j for j in coord.trabajos() if j.state == "RUNNING" and j.node_id == "node2"]
        if not en_node2:
            return None
        # Para T7 se prefiere un MLP/CNN (tienen checkpoint por época).
        con_ckpt = [j for j in en_node2 if j.model_type in ("mlp", "cnn")]
        if not con_ckpt or args.epocas_antes <= 0:
            return en_node2[0]
        listos = [j for j in con_ckpt if j.epoch >= args.epocas_antes]
        return listos[0] if listos else None

    limite_kill = 900 if args.epocas_antes > 0 else 180
    if args.epocas_antes > 0:
        print(f"  (si es MLP/CNN, se espera a que lleve {args.epocas_antes} épocas para que haya checkpoint)")
    v0 = esperar(victima_en_curso, "un trabajo listo para matar en node2", limite_kill, cada_s=0.2)
    victima, tipo, epoca = v0.job_id, v0.model_type, v0.epoch
    compose("kill", "node2")
    print(f"node2 muerto (docker kill) con {victima} ({tipo}, época {epoca}) en curso")

    esperar_fin(coord, job_ids, args.limite)
    guardar_logs_compose("coordinator", "node1", "node2")
    jobs, s, checks = checks_comunes(coord, job_ids)
    v = next((j for j in jobs if j.job_id == victima), None)
    checks["T4: node2 detectado como DOWN"] = s["nodos"].get("node2") == "DOWN"
    checks["T4: reassigned >= 1"] = s["reassigned"] >= 1
    checks["T4: el trabajo de node2 se retomó (attempts >= 2)"] = bool(v) and v.attempts >= 2
    if tipo in ("mlp", "cnn") and epoca >= 1:
        lineas = [l for l in logs_de("node1").splitlines()
                  if victima in l and ("resumiendo desde epoca" in l or "checkpoint encontrado" in l)]
        for l in lineas:
            print(f"  node1: {l.strip()}")
        checks[f"T7: node1 retomó {victima} desde checkpoint ('resumiendo desde epoca')"] = any(
            "resumiendo desde epoca" in l for l in lineas)
    else:
        print("  T7 no aplica: el trabajo matado no era MLP/CNN con épocas "
              "(usa --file shared/examples/request_reference_cnn.json)")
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
    # Al arrancar, el coordinador ve latidos viejos y puede marcar DOWN un
    # momento; el siguiente latido (cada 2 s) los regresa a UP.
    print("Esperando a que node1 y node2 vuelvan a UP tras el reinicio...")
    try:
        esperar(lambda: all(coord.snapshot()["nodos"].get(n) == "UP" for n in ("node1", "node2")),
                "node1 y node2 en UP", 30)
    except SystemExit:
        pass  # se reporta como FALLA abajo
    guardar_logs_compose("coordinator", "node1", "node2")
    jobs, s, checks = checks_comunes(coord, job_ids)
    checks["T6: no se perdió ningún DONE con el reinicio"] = despues["done"] >= antes["done"]
    checks["T6: node1 y node2 siguen UP (re-registro)"] = (
        s["nodos"].get("node1") == "UP" and s["nodos"].get("node2") == "UP")
    return inicio, s, checks, ""


def escenario_lento(args):
    # Por defecto el grid lineal (8): el nodo lento toma 4 (su Bulkhead lineal completo).
    # Con todos sus lugares ocupados mientras "espera", no puede volver a pedir sus propios
    # trabajos cuando el coordinador los reasigna; los toma el nodo de relevo.
    # Se fija en el entorno de TODO el escenario: si un "docker compose up" posterior
    # no la lleva, Compose cree que cambió la config y RECREA el coordinador a mitad.
    os.environ["TIMEOUT_SCALE"] = str(args.timeout_scale)
    coord = preparar(["coordinator"], not args.no_build)
    print(f"Levantando el nodo lento '{NODO_LENTO}' (SIMULATE_SLOW=200)...")
    compose("run", "-d", "--no-deps", "--name", NODO_LENTO,
            "-e", "SIMULATE_SLOW=200", "-e", f"NODE_ID={NODO_LENTO}", "node2")
    esperar(lambda: coord.snapshot()["nodos"].get(NODO_LENTO) == "UP",
            "a que se registre el nodo lento", 180)
    inicio = time.time()
    _, job_ids = enviar_todo(coord, args.file)
    lleno = min(BULKHEAD["lineal"], len(job_ids))

    def del_lento():
        return [j.job_id for j in coord.trabajos()
                if j.node_id == NODO_LENTO and j.state == "RUNNING"]

    victimas = esperar(lambda: (lambda v: v if len(v) >= lleno else None)(del_lento()),
                       f"que el nodo lento tome {lleno} trabajos", 120, cada_s=0.2)
    print(f"El nodo lento tiene {len(victimas)} trabajos. Levantando el nodo de relevo...")
    # "run --no-deps" y no "up": "up" puede RECREAR el coordinador (dependencia) a mitad
    # de la prueba, y entonces el trabajo vuelve a PENDING por recuperación, no por timeout.
    compose("run", "-d", "--no-deps", "--name", NODO_RELEVO,
            "-e", f"NODE_ID={NODO_RELEVO}", "node1")

    esperar_fin(coord, job_ids, args.limite)
    print("Esperando a que el nodo lento reporte tarde y el coordinador lo descarte...")
    try:
        esperar(lambda: coord.snapshot()["duplicates_discarded"] >= 1,
                "duplicates_discarded >= 1", 120, cada_s=2)
    except SystemExit:
        pass  # se reporta como FALLA abajo
    guardar_logs_compose("coordinator")
    jobs, s, checks = checks_comunes(coord, job_ids, contenedor=NODO_RELEVO)
    de_victimas = [j for j in jobs if j.job_id in set(victimas)]
    checks["T5: reasignado por timeout (reassigned >= 1)"] = s["reassigned"] >= 1
    checks[f"T5: los {len(victimas)} trabajos del lento los terminó el relevo (attempts >= 2)"] = (
        len(de_victimas) == len(victimas)
        and all(j.attempts >= 2 and j.node_id == NODO_RELEVO for j in de_victimas))
    checks["T5: resultado tardío descartado (duplicates_discarded >= 1)"] = s["duplicates_discarded"] >= 1
    quitar_extras(mostrar_logs=not all(checks.values()))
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
    guardar_logs_compose("coordinator", "node1", "node2")
    jobs, s, checks = checks_comunes(coord, job_ids)
    primero = [j for j in job_ids if j in set(job_ids_3)]
    checks["T2: mismos job_id al reenviar (SHA-256 determinista)"] = (
        set(job_ids_2) <= set(job_ids) and set(job_ids_3) <= set(job_ids))
    checks["T2: already_existing coincide con lo reenviado"] = ya == len(job_ids_3) == len(primero)
    checks["T2: DONE no crece al reenviar"] = s["done"] == len(set(job_ids))
    return inicio, s, checks, ""


def escenario_breaker(args):
    """T9: un nodo que falla todo (DATA_DIR inexistente) abre su circuit breaker."""
    coord = preparar(["coordinator"], not args.no_build)
    print(f"Levantando el nodo roto '{NODO_ROTO}' (DATA_DIR=/no-existe)...")
    compose("run", "-d", "--no-deps", "--name", NODO_ROTO,
            "-e", "DATA_DIR=/no-existe", "-e", f"NODE_ID={NODO_ROTO}", "node2")
    esperar(lambda: coord.snapshot()["nodos"].get(NODO_ROTO) == "UP",
            "a que se registre el nodo roto", 180)
    inicio = time.time()
    _, job_ids = enviar_todo(coord, args.file)

    def degradado():
        s = coord.snapshot()
        return s if s["nodos"].get(NODO_ROTO) == "DEGRADED" else None

    visto = esperar(degradado, f"que {NODO_ROTO} pase a DEGRADED", 120, cada_s=0.2)
    print(f"{NODO_ROTO} en DEGRADED (breaker OPEN) tras sus fallas. Levantando el nodo sano...")
    compose("run", "-d", "--no-deps", "--name", NODO_RELEVO,
            "-e", f"NODE_ID={NODO_RELEVO}", "node1")

    esperar_fin(coord, job_ids, args.limite)
    guardar_logs_compose("coordinator")
    jobs, s, checks = checks_comunes(coord, job_ids, contenedor=NODO_RELEVO)
    fallidos_antes = [j for j in jobs if j.attempts >= 2]
    checks[f"T9: {NODO_ROTO} pasó a DEGRADED (circuit breaker OPEN)"] = bool(visto)
    checks["T9: los trabajos que falló el nodo roto los terminó el sano"] = bool(fallidos_antes) and all(
        j.state == "DONE" and j.node_id == NODO_RELEVO for j in fallidos_antes)
    quitar_extras(mostrar_logs=not all(checks.values()))
    return inicio, s, checks, ""


ESCENARIOS = {
    "nodo": escenario_nodo,
    "coordinador": escenario_coordinador,
    "lento": escenario_lento,
    "repetido": escenario_repetido,
    "breaker": escenario_breaker,
}


def main(argv=None):
    ap = argparse.ArgumentParser(description="Pruebas de caos en Docker")
    ap.add_argument("escenario", choices=sorted(ESCENARIOS))
    ap.add_argument("--file", action="append", help="petición JSON (se puede repetir)")
    ap.add_argument("--limite", type=float, default=900)
    ap.add_argument("--no-build", action="store_true")
    ap.add_argument("--timeout-scale", type=float, default=0.5,
                    help="solo para 'lento': escala de timeouts del coordinador")
    ap.add_argument("--epocas-antes", type=int, default=2,
                    help="solo para 'nodo': épocas de un MLP/CNN antes del docker kill (T7)")
    ap.add_argument("--evidencia", help="carpeta donde guardar resultado y logs en UTF-8")
    args = ap.parse_args(argv)
    args.file = args.file or list(POR_DEFECTO)

    EVIDENCIA["dir"], EVIDENCIA["escenario"] = args.evidencia, args.escenario
    inicio, s, checks, nota = ESCENARIOS[args.escenario](args)
    lineas = [f"Escenario '{args.escenario}' en {time.time() - inicio:.0f} s | "
              f"done={s['done']} failed={s['failed']} reassigned={s['reassigned']} "
              f"descartados={s['duplicates_discarded']} nodos={s['nodos']}"]
    lineas += [("PASA  " if ok else "FALLA ") + nombre for nombre, ok in checks.items()]
    todo_ok = all(checks.values())
    if not todo_ok and nota:
        lineas.append(nota)
    lineas.append("CAOS OK" if todo_ok else "CAOS CON FALLAS")
    reporte = "\n".join(lineas)
    print("\n" + reporte)
    _guardar("resultado.txt", f"Comando: python -m tests.chaos {' '.join(argv or sys.argv[1:])}\n"
                              f"Fecha: {time.strftime('%Y-%m-%d %H:%M:%S')}\n\n{reporte}\n")
    return 0 if todo_ok else 1


if __name__ == "__main__":
    sys.exit(main())
