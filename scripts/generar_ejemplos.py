"""Genera pacientes SINTÉTICOS de ejemplo (series por hora) y la plantilla CSV para la aplicación.

Ningún valor proviene de MIMIC-III: cada paciente se simula como una serie de tiempo de 48 horas con perfiles
inventados (estable, intermedio y crítico), con mediciones irregulares y exámenes que a veces faltan, como en una UCI.
La app calcula las 158 variables internas automáticamente mediante src/series.py + src/caracteristicas.py.

Uso, desde la raíz del repositorio:
    python scripts/generar_ejemplos.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

from src.modelo import cargar_modelo, columnas_del_modelo, predecir  # noqa: E402
from src.series import ORDEN_EJEMPLOS, ORDEN_PLANTILLA, procesar_series  # noqa: E402

SEMILLA = 2026

# Valores de partida y final (hora 0 -> hora 48) de cada perfil inventado
PERFILES = {
    "estable": dict(
        edad=(40, 70), hr=(82, 74), sbp=(118, 128), dbp=(62, 68), rr=(17, 16), spo2=(97, 97.5),
        temp=(36.8, 36.9), glu=(150, 125), ph=(7.38, 7.41), gcs=(12, 15),
        p_gcs=0.5, p_ph=0.3, p_peso=0.9,
    ),
    "intermedio": dict(
        edad=(62, 80), hr=(98, 94), sbp=(108, 110), dbp=(58, 58), rr=(21, 21), spo2=(95.5, 95),
        temp=(37.4, 37.6), glu=(175, 160), ph=(7.33, 7.35), gcs=(10, 11),
        p_gcs=0.6, p_ph=0.6, p_peso=0.85,
    ),
    "critico": dict(
        edad=(70, 89), hr=(108, 116), sbp=(102, 92), dbp=(55, 50), rr=(24, 27), spo2=(94, 91),
        temp=(37.9, 38.3), glu=(190, 175), ph=(7.29, 7.25), gcs=(8, 6),
        p_gcs=0.85, p_ph=0.9, p_peso=0.8,
    ),
}


def tiempos(rng, cada_horas):
    """Momentos de medición irregulares entre 0 y 48 h."""
    t, salida = rng.uniform(0, cada_horas), []
    while t < 48:
        salida.append(round(t, 3))
        t += rng.uniform(0.6, 1.4) * cada_horas
    return np.array(salida)


def trayectoria(rng, t, inicio, fin, ruido):
    return inicio + (fin - inicio) * (t / 48) + rng.normal(0, ruido, len(t))


def simular_estancia(rng, icustay, perfil):
    p = PERFILES[perfil]
    filas = {}

    def anotar(t, columna, valores):
        for ti, v in zip(t, valores):
            filas.setdefault(ti, {})[columna] = v

    t_vit = tiempos(rng, 0.8)
    sbp = trayectoria(rng, t_vit, *p["sbp"], 6)
    dbp = np.minimum(trayectoria(rng, t_vit, *p["dbp"], 4), sbp - 15)
    anotar(t_vit, "systolic BP", sbp)
    anotar(t_vit, "diastolic BP", dbp)
    anotar(t_vit, "mean BP", dbp + (sbp - dbp) / 3)
    anotar(t_vit, "heart rate", trayectoria(rng, t_vit, *p["hr"], 5))
    anotar(t_vit, "respiratory rate", trayectoria(rng, t_vit, *p["rr"], 2))
    anotar(t_vit, "oxygen saturation", np.clip(trayectoria(rng, t_vit, *p["spo2"], 1.2), 80, 100))
    t_temp = tiempos(rng, 4)
    anotar(t_temp, "temperature", trayectoria(rng, t_temp, *p["temp"], 0.25))
    t_glu = tiempos(rng, 6)
    anotar(t_glu, "glucose", trayectoria(rng, t_glu, *p["glu"], 20))
    if rng.random() < p["p_ph"]:
        t_ph = tiempos(rng, 8)
        anotar(t_ph, "pH", trayectoria(rng, t_ph, *p["ph"], 0.03))
    if rng.random() < p["p_gcs"]:
        t_gcs = tiempos(rng, 4)
        anotar(t_gcs, "glasgow coma scale", np.clip(np.round(trayectoria(rng, t_gcs, *p["gcs"], 0.8)), 3, 15))

    df = pd.DataFrame.from_dict(filas, orient="index").sort_index().rename_axis("hours").reset_index()
    df["icustay"] = icustay
    df["age"] = round(rng.uniform(*p["edad"]), 1)
    df["gender"] = int(rng.choice([1, 2]))
    df["weight"] = np.nan
    if rng.random() < p["p_peso"]:
        df.loc[0, "weight"] = round(rng.normal(75, 14), 1)
    return df


def main():
    rng = np.random.default_rng(SEMILLA)
    series, perfil_de = [], {}
    for i, perfil in enumerate(["estable", "intermedio", "critico"] * 4, start=1):
        icustay = f"SINT-{i:02d}"
        perfil_de[icustay] = perfil
        series.append(simular_estancia(rng, icustay, perfil))

    crudas = pd.concat(series, ignore_index=True).reindex(columns=ORDEN_EJEMPLOS).round(2)
    (RAIZ / "data").mkdir(exist_ok=True)
    crudas.to_csv(RAIZ / "data" / "ejemplo_series_sinteticas.csv", index=False)
    pd.DataFrame(columns=ORDEN_PLANTILLA).to_csv(RAIZ / "data" / "plantilla_series_horarias.csv", index=False)

    modelo = cargar_modelo()
    r = procesar_series(crudas, columnas_del_modelo(modelo))
    assert r.valido, f"Error procesando ejemplos sintéticos: {r.errores}"
    pred = predecir(modelo, r.variables)
    pred["perfil"] = [perfil_de[idx] for idx in pred.index]
    print(pred[["perfil", "probabilidad", "nivel_riesgo", "alerta"]])
    print(f"\nGuardados {len(pred)} pacientes sintéticos ({len(crudas)} registros horarios) y plantilla en data/")


if __name__ == "__main__":
    main()
