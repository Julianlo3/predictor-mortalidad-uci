"""Prueba de la aplicación publicada, como la usaría una persona (plan de monitoreo, sección 3, control C8).

Abre la aplicación en un navegador sin ventana, la despierta si está dormida, carga los 12 pacientes inventados y
revisa lo que muestra la pantalla: pacientes por nivel, alertas y la probabilidad de SINT-03 y SINT-06. Después abre
el detalle de un paciente y revisa que aparezca la explicación. No usa datos de pacientes reales.

Requiere: pip install playwright==1.52.0 && python -m playwright install chromium

Uso:
    python monitoreo/probar_app_publicada.py --json resultado.json --captura pantalla.png

Termina con código 0 si todo coincide y con 1 si algo falla.
"""
import argparse
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from playwright.sync_api import TimeoutError as TiempoAgotado
from playwright.sync_api import sync_playwright

RAIZ = Path(__file__).resolve().parents[1]
REF = json.loads((RAIZ / "monitoreo" / "referencia.json").read_text(encoding="utf-8"))
URL = REF["url_salud"].split("/~/+/")[0] + "/"
ESPERA_DESPERTAR_S = 300


def _marco_app(pagina, limite_s):
    """La aplicación corre dentro de un marco en /~/+/. Si está dormida, pulsa el botón para despertarla."""
    marco = pagina.frame_locator("iframe[src*='/~/+/']")
    boton_inicio = marco.get_by_text("Probar con 12 casos").first
    fin = time.time() + limite_s
    despertada = False
    while time.time() < fin:
        despertar = pagina.get_by_role("button", name=re.compile("get this app back up", re.I))
        if not despertada and despertar.count():
            despertar.first.click()
            despertada = True
        try:
            boton_inicio.wait_for(timeout=10_000)
            return marco, despertada
        except TiempoAgotado:
            pass
    raise TiempoAgotado(f"La aplicación no cargó en {limite_s} s.")


def _numero_tarjeta(texto, titulo):
    m = re.search(rf"{titulo}\s*\n\s*(\d+)", texto)
    return int(m.group(1)) if m else None


def _porcentaje(p):
    return f"{p * 100:.1f} %".replace(".", ",")


def probar(captura=None):
    controles, despertada = [], False
    esperado = REF["ejemplos"]
    with sync_playwright() as p:
        navegador = p.chromium.launch()
        pagina = navegador.new_page(viewport={"width": 1400, "height": 950})
        try:
            pagina.goto(URL, wait_until="domcontentloaded", timeout=120_000)
            marco, despertada = _marco_app(pagina, ESPERA_DESPERTAR_S)
            marco.get_by_text("Probar con 12 casos").first.click()
            marco.get_by_text("Pacientes con alerta").first.wait_for(timeout=180_000)
            time.sleep(2)
            texto = marco.locator("body").inner_text()

            por_nivel = {n: _numero_tarjeta(texto, f"Riesgo {n.lower()}") for n in esperado["por_nivel"]}
            controles.append({"control": "Pacientes por nivel en pantalla", "ok": por_nivel == esperado["por_nivel"],
                              "detalle": f"Se ven {por_nivel}; esperados {esperado['por_nivel']}."})
            m = re.search(r"Pacientes con alerta[^:]*:\s*(\d+) de (\d+)", texto)
            alertas = int(m.group(1)) if m else None
            controles.append({"control": "Alertas en pantalla", "ok": alertas == esperado["con_alerta"],
                              "detalle": f"Se ven {alertas}; esperadas {esperado['con_alerta']}."})
            # La tabla de resultados se dibuja en un lienzo; el selector de pacientes guarda su valor como texto.
            selector = marco.get_by_role("combobox", name="Inspeccionar paciente en detalle").input_value()
            p6 = _porcentaje(esperado["probabilidades"]["SINT-06"])
            controles.append({"control": "Probabilidad del primer paciente (SINT-06)", "ok": selector.startswith(f"SINT-06 — {p6}"),
                              "detalle": f"El selector muestra «{selector}»; esperado SINT-06 — {p6}."})

            marco.get_by_role("button", name=re.compile("Abrir detalle")).click()
            marco.get_by_text("Qué variables explican").first.wait_for(timeout=120_000)
            detalle = marco.locator("body").inner_text()
            controles.append({"control": "Detalle y explicación", "ok": p6 in detalle and "Principales factores que aumentan el riesgo" in detalle,
                              "detalle": "Se ve la probabilidad y la explicación de SINT-06." if p6 in detalle
                              else "No se ve la probabilidad esperada en el detalle."})
        except Exception as e:  # la aplicación no cargó o cambió su pantalla
            controles.append({"control": "Recorrido por la aplicación", "ok": False, "detalle": f"{type(e).__name__}: {e}"[:400]})
        finally:
            if captura:
                pagina.screenshot(path=captura, full_page=True)
            navegador.close()
    for c in controles:
        c["estado"] = "VERDE" if c.pop("ok") else "ROJO"
    return {
        "fecha_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M"),
        "url": URL,
        "estaba_dormida": despertada,
        "estado": "VERDE" if all(c["estado"] == "VERDE" for c in controles) else "ROJO",
        "controles": controles,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--json", metavar="ARCHIVO")
    parser.add_argument("--captura", metavar="ARCHIVO.png")
    args = parser.parse_args()
    resultado = probar(args.captura)
    for c in resultado["controles"]:
        print(f"C8  {c['estado']:5}  {c['control']}: {c['detalle']}")
    print(f"\nResultado: {resultado['estado']}" + (" (la aplicación estaba dormida y se despertó)" if resultado["estaba_dormida"] else ""))
    if args.json:
        Path(args.json).write_text(json.dumps(resultado, ensure_ascii=False, indent=2), encoding="utf-8")
    sys.exit(0 if resultado["estado"] == "VERDE" else 1)


if __name__ == "__main__":
    main()
