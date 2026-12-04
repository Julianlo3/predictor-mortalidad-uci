"""Une los resultados de los controles en un texto para la bitácora y para los avisos de GitHub.

Uso: python monitoreo/resumen_markdown.py controles.json app.json > resumen.md
Escribe ROJO o VERDE en la primera línea del archivo estado.txt.
"""
import json
import os
import sys
from pathlib import Path


PASOS_INSTALACION = (
    ("INSTALACION_LIBRERIAS", "Falló la instalación de las librerías: no se ejecutó ningún control."),
    ("INSTALACION_NAVEGADOR", "Falló la instalación del navegador: no se ejecutó C8. C0 a C7 sí se ejecutaron."),
)


def resumen(archivos):
    lineas, rojo = [], False
    for variable, texto in PASOS_INSTALACION:
        if os.environ.get(variable) == "failure":
            lineas.append(f"- **ROJO** — {texto} Ver el registro de la ejecución.")
            rojo = True
    for ruta in archivos:
        p = Path(ruta)
        if not p.exists():
            lineas.append(f"- **ROJO** — No se generó `{p.name}`: el paso que lo crea falló antes de terminar.")
            rojo = True
            continue
        datos = json.loads(p.read_text(encoding="utf-8"))
        rojo |= datos["estado"] != "VERDE"
        for c in datos["controles"]:
            codigo = c.get("codigo", "C8")
            lineas.append(f"- **{c['estado']}** {codigo} {c['control']}: {c['detalle']}")
        if datos.get("estaba_dormida"):
            lineas.append("- La aplicación estaba dormida y la prueba la despertó.")
    estado = "ROJO" if rojo else "VERDE"
    servidor = os.environ.get("GITHUB_SERVER_URL", "")
    ejecucion = (f"{servidor}/{os.environ['GITHUB_REPOSITORY']}/actions/runs/{os.environ['GITHUB_RUN_ID']}"
                 if os.environ.get("GITHUB_RUN_ID") else "ejecución local")
    commit = os.environ.get("GITHUB_SHA", "")[:7] or "local"
    encabezado = f"### {estado} — revisión del {os.environ.get('FECHA', '')} (commit {commit})\n\nEjecución: {ejecucion}\n"
    return estado, encabezado + "\n" + "\n".join(lineas) + "\n"


if __name__ == "__main__":
    estado, texto = resumen(sys.argv[1:])
    Path("estado.txt").write_text(estado + "\n", encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    print(texto)
