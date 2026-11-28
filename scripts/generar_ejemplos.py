"""Genera pacientes SINTÉTICOS de ejemplo para la aplicación.

Ningún valor proviene de MIMIC-III: cada paciente se simula como una serie de tiempo de 48 horas con perfiles
inventados (estable, intermedio y crítico), con mediciones irregulares y exámenes que a veces faltan, como en una UCI.
Después se le aplican las mismas transformaciones de la Fase 3 (src/caracteristicas.py) para obtener las 158
variables que espera el modelo. Se guardan las dos versiones: las series por hora (formato del dataset original) y
las 158 variables ya calculadas.

Uso, desde la raíz del repositorio:
    python scripts/generar_ejemplos.py
"""
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
from src.caracteristicas import construir_variables  # noqa: E402
SEMILLA = 2026

# Valores de partida y final (hora 0 → hora 48) de cada perfil inventado
PERFILES = {
    "estable": dict(edad=(40, 70), hr=(82, 74), sbp=(118, 128), dbp=(62, 68), rr=(17, 16), spo2=(97, 97.5),
                    temp=(36.8, 36.9), glu=(150, 125), ph=(7.38, 7.41), gcs=(12, 15),
                    p_gcs=0.5, p_ph=0.3, p_peso=0.9),
    "intermedio": dict(edad=(62, 80), hr=(98, 94), sbp=(108, 110), dbp=(58, 58), rr=(21, 21), spo2=(95.5, 95),
                       temp=(37.4, 37.6), glu=(175, 160), ph=(7.33, 7.35), gcs=(10, 11),
                       p_gcs=0.6, p_ph=0.6, p_peso=0.85),
    "critico": dict(edad=(70, 89), hr=(108, 116), sbp=(102, 92), dbp=(55, 50), rr=(24, 27), spo2=(94, 91),
                    temp=(37.9, 38.3), glu=(190, 175), ph=(7.29, 7.25), gcs=(8, 6),
                    p_gcs=0.85, p_ph=0.9, p_peso=0.8),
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
    # Series por hora en el formato del dataset original (redondeadas como en un registro real)
    crudas = pd.concat(series, ignore_index=True)
    orden = ["icustay", "hours", "diastolic BP", "glasgow coma scale", "glucose", "heart rate", "mean BP",
             "oxygen saturation", "respiratory rate", "systolic BP", "temperature", "age", "gender", "pH", "weight"]
    crudas = crudas.reindex(columns=orden).round(2).rename(columns={"icustay": "id_paciente"})
    variables = construir_variables(crudas.rename(columns={"id_paciente": "icustay"}))

    modelo = joblib.load(RAIZ / "models" / "modelo_final_calibrado.joblib")
    columnas = list(modelo.feature_names_in_)
    faltan = set(columnas) - set(variables.columns)
    assert not faltan, f"El pipeline no generó: {sorted(faltan)}"

    ejemplos = variables[["icustay"] + columnas].rename(columns={"icustay": "id_paciente"})
    ejemplos = ejemplos.sort_values("id_paciente").reset_index(drop=True)
    (RAIZ / "data").mkdir(exist_ok=True)
    ejemplos.to_csv(RAIZ / "data" / "ejemplo_pacientes_sinteticos.csv", index=False)
    pd.DataFrame(columns=["id_paciente"] + columnas).to_csv(RAIZ / "data" / "plantilla_entrada.csv", index=False)
    crudas.to_csv(RAIZ / "data" / "ejemplo_series_sinteticas.csv", index=False)
    pd.DataFrame(columns=orden).rename(columns={"icustay": "id_paciente"}).to_csv(
        RAIZ / "data" / "plantilla_series_horarias.csv", index=False)

    prob = modelo.predict_proba(ejemplos[columnas])[:, 1]
    resumen = pd.DataFrame({"perfil": ejemplos["id_paciente"].map(perfil_de).to_numpy(), "probabilidad": prob.round(3)},
                           index=ejemplos["id_paciente"])
    print(resumen)
    print(f"\nGuardados {len(ejemplos)} pacientes sintéticos con {len(columnas)} variables en data/")


if __name__ == "__main__":
    main()
