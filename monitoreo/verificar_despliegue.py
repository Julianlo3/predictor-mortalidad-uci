"""Controles automáticos de la aplicación (plan de monitoreo, sección 3).

Compara el código del repositorio con la versión de referencia de monitoreo/referencia.json sin usar datos de
pacientes: revisa el archivo del modelo, las librerías, los umbrales y los 12 pacientes inventados. Con --url
también pregunta a Streamlit si la aplicación publicada está en marcha.

Uso, desde la raíz del repositorio:
    python monitoreo/verificar_despliegue.py
    python monitoreo/verificar_despliegue.py --url --json resultado.json

Termina con código 0 si todo está en VERDE y con 1 si algún control está en ROJO.
"""
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import urllib.request
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

REFERENCIA = RAIZ / "monitoreo" / "referencia.json"
MODELO = RAIZ / "models" / "modelo_final_calibrado.joblib"
EJEMPLOS = RAIZ / "data" / "ejemplo_series_sinteticas.csv"


def _control(codigo, nombre, ok, detalle):
    return {"codigo": codigo, "control": nombre, "estado": "VERDE" if ok else "ROJO", "detalle": detalle}


def _estado_plataforma(url_salud):
    """Solo informativo: esta dirección de Streamlit Community Cloud no está documentada y puede cambiar."""
    try:
        url = url_salud.split("/~/+/")[0] + "/api/v2/app/status"
        pedido = urllib.request.Request(url, headers={"User-Agent": "monitoreo-predictor-uci"})
        with urllib.request.urlopen(pedido, timeout=30) as r:
            datos = json.loads(r.read(4000))
        limitada = "sí" if datos.get("isCpuThrottled") else "no"
        return f" Streamlit publicado: {datos.get('streamlitVersion', '?')}; CPU limitada: {limitada}."
    except Exception:
        return ""


def c0_aplicacion_publicada(url, intentos=3):
    """Streamlit responde «ok» en su dirección de salud solo si la aplicación está en marcha."""
    ultimo = ""
    for _ in range(intentos):
        try:
            pedido = urllib.request.Request(url, headers={"User-Agent": "monitoreo-predictor-uci"})
            with urllib.request.urlopen(pedido, timeout=60) as r:
                cuerpo = r.read(200).decode("utf-8", "replace").strip()
                if r.status == 200 and cuerpo == "ok":
                    return _control("C0", "Aplicación publicada en marcha", True, "Streamlit respondió «ok»." + _estado_plataforma(url))
                ultimo = f"código {r.status}, respuesta «{cuerpo[:60]}»"
        except Exception as e:  # red caída, tiempo agotado o error HTTP
            ultimo = f"{type(e).__name__}: {e}"
    return _control("C0", "Aplicación publicada en marcha", False, f"No respondió «ok» ({ultimo}).")


def c1_huella_modelo(ref):
    huella = hashlib.sha256(MODELO.read_bytes()).hexdigest()
    return _control("C1", "Huella SHA-256 del modelo", huella == ref["modelo_sha256"],
                    f"Obtenida {huella[:12]}…; esperada {ref['modelo_sha256'][:12]}….")


def c2_librerias(ref):
    fijadas = dict(re.findall(r"^([A-Za-z0-9_.-]+)==([^\s#]+)", (RAIZ / "requirements.txt").read_text(encoding="utf-8"), re.M))
    fallas = []
    for nombre, esperada in ref["librerias"].items():
        try:
            instalada = version(nombre)
        except PackageNotFoundError:
            instalada = "no instalada"
        if instalada != esperada:
            fallas.append(f"{nombre} instalada {instalada}")
        if fijadas.get(nombre) != esperada:
            fallas.append(f"{nombre} en requirements.txt {fijadas.get(nombre, 'sin fijar')}")
    detalle = "Todas coinciden." if not fallas else "Esperadas " + ", ".join(
        f"{k} {v}" for k, v in ref["librerias"].items()) + ". Diferencias: " + "; ".join(fallas) + "."
    return _control("C2", "Versiones de las librerías", not fallas, detalle)


def c3_umbrales(ref):
    from src.modelo import CORTES_RIESGO, UMBRAL_ALERTA

    ok = UMBRAL_ALERTA == ref["umbral_alerta"] and list(CORTES_RIESGO) == ref["cortes_riesgo"]
    return _control("C3", "Umbral de alerta y cortes de riesgo", ok,
                    f"Alerta {UMBRAL_ALERTA}, cortes {list(CORTES_RIESGO)}; esperados {ref['umbral_alerta']} y {ref['cortes_riesgo']}.")


def c4_variables(ref, columnas):
    huella = hashlib.sha256("\n".join(columnas).encode()).hexdigest()[:16]
    ok = len(columnas) == ref["n_variables"] and huella == ref["variables_sha256_16"]
    return _control("C4", "Variables que espera el modelo", ok,
                    f"{len(columnas)} variables (esperadas {ref['n_variables']}); nombres y orden {'iguales' if huella == ref['variables_sha256_16'] else 'distintos'}.")


def c5_c6_c7_ejemplos(ref, modelo, columnas):
    import pandas as pd

    from src.modelo import predecir
    from src.series import procesar_series

    esperado = ref["ejemplos"]
    r = procesar_series(pd.read_csv(EJEMPLOS), columnas)
    if not r.valido:
        texto = "No se pudieron procesar los ejemplos: " + " ".join(r.errores)
        return [_control(c, n, False, texto) for c, n in (("C5", "Ejemplos por nivel de riesgo"),
                                                           ("C6", "Ejemplos con alerta"),
                                                           ("C7", "Probabilidad de los 12 ejemplos"))]
    pred = predecir(modelo, r.variables)
    por_nivel = {n: int((pred["nivel_riesgo"] == n).sum()) for n in esperado["por_nivel"]}
    alertas = int(pred["alerta"].sum())
    difs = {pid: abs(float(pred.loc[pid, "probabilidad"]) - p) if pid in pred.index else float("inf")
            for pid, p in esperado["probabilidades"].items()}
    peor = max(difs, key=difs.get)
    fuera = [pid for pid, d in difs.items() if d > esperado["tolerancia"]]
    return [
        _control("C5", "Ejemplos por nivel de riesgo", por_nivel == esperado["por_nivel"],
                 f"Obtenidos {por_nivel}; esperados {esperado['por_nivel']}."),
        _control("C6", "Ejemplos con alerta", alertas == esperado["con_alerta"],
                 f"Obtenidos {alertas}; esperados {esperado['con_alerta']}."),
        _control("C7", "Probabilidad de los 12 ejemplos", not fuera,
                 f"Mayor diferencia: {peor}, {difs[peor] * 100:.3f} puntos (tolerancia {esperado['tolerancia'] * 100:.2f})."
                 + (f" Fuera de tolerancia: {', '.join(fuera)}." if fuera else "")),
    ]


def _commit():
    if os.environ.get("GITHUB_SHA"):
        return os.environ["GITHUB_SHA"][:7]
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=RAIZ, capture_output=True,
                              text=True, timeout=10).stdout.strip() or "desconocido"
    except Exception:
        return "desconocido"


def verificar(con_url=False):
    ref = json.loads(REFERENCIA.read_text(encoding="utf-8"))
    controles = []
    if con_url:
        controles.append(c0_aplicacion_publicada(ref["url_salud"]))
    controles += [c1_huella_modelo(ref), c2_librerias(ref), c3_umbrales(ref)]
    if controles[-3]["estado"] == "ROJO":
        texto = "No se cargó el modelo porque su huella no coincide (un archivo .joblib desconocido puede ejecutar código)."
        controles += [_control(c, n, False, texto) for c, n in (("C4", "Variables que espera el modelo"),
                                                                 ("C5", "Ejemplos por nivel de riesgo"),
                                                                 ("C6", "Ejemplos con alerta"),
                                                                 ("C7", "Probabilidad de los 12 ejemplos"))]
    else:
        from src.modelo import cargar_modelo, columnas_del_modelo

        modelo = cargar_modelo()
        columnas = columnas_del_modelo(modelo)
        controles.append(c4_variables(ref, columnas))
        controles += c5_c6_c7_ejemplos(ref, modelo, columnas)
    estado = "VERDE" if all(c["estado"] == "VERDE" for c in controles) else "ROJO"
    return {
        "fecha_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M"),
        "commit": _commit(),
        "python": sys.version.split()[0],
        "estado": estado,
        "controles": controles,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--url", action="store_true", help="incluir C0: preguntar a la aplicación publicada si está en marcha")
    parser.add_argument("--json", metavar="ARCHIVO", help="guardar el resultado en un archivo JSON")
    args = parser.parse_args()
    resultado = verificar(con_url=args.url)
    for c in resultado["controles"]:
        print(f"{c['codigo']}  {c['estado']:5}  {c['control']}: {c['detalle']}")
    print(f"\nResultado: {resultado['estado']} (commit {resultado['commit']}, Python {resultado['python']})")
    if args.json:
        Path(args.json).write_text(json.dumps(resultado, ensure_ascii=False, indent=2), encoding="utf-8")
    sys.exit(0 if resultado["estado"] == "VERDE" else 1)


if __name__ == "__main__":
    main()
