"""Construcción de las 158 variables del modelo a partir de series de tiempo por estancia.

Es una copia fiel de la Fase 3 V6 del proyecto (notebook «Fase 3 - Preparacion de datosV6»): mismos límites
fisiológicos, mismas agregaciones, mismas ventanas de 12 h, mismas 10 medidas de antropy y mismos indicadores
de dato faltante. La aplicación lo usa cuando se cargan series por hora, y también genera los pacientes sintéticos
de ejemplo (scripts/generar_ejemplos.py). Aplicado al CSV original completo, con la partición de la Fase 3, reproduce
las métricas de prueba del modelo (ver tests/test_app.py).

Entrada: un DataFrame con las columnas del archivo original de MIMIC-III
(icustay, hours, signos vitales, age, gender, weight), una fila por momento de registro.
"""
import warnings

import numpy as np
import pandas as pd

LIMITES = {
    "diastolic BP": (20, 200),
    "systolic BP": (40, 300),
    "mean BP": (30, 220),
    "heart rate": (20, 250),
    "respiratory rate": (4, 80),
    "oxygen saturation": (30, 100),
    "temperature": (25, 45),
    "glucose": (10, 1000),
    "pH": (6.5, 7.8),
    "glasgow coma scale": (3, 15),
    "weight": (15, 400),
}

VARIABLES_TIEMPO = {
    "diastolic BP": "diastolic_bp",
    "systolic BP": "systolic_bp",
    "mean BP": "mean_bp",
    "heart rate": "heart_rate",
    "respiratory rate": "resp_rate",
    "temperature": "temperature",
    "glucose": "glucose",
    "pH": "ph",
    "shock_index": "shock_index",
    "glasgow coma scale": "gcs",
    "oxygen saturation": "spo2",
}
ESTADISTICOS = ["mean", "min", "max", "std"]
VENTANA_HORAS = 12
SENALES_VENTANA = {c: n for c, n in VARIABLES_TIEMPO.items() if c not in ("glucose", "pH", "glasgow coma scale")}
SENALES_COMPLEJIDAD = {
    "heart rate": "heart_rate",
    "systolic BP": "systolic_bp",
    "diastolic BP": "diastolic_bp",
    "mean BP": "mean_bp",
    "respiratory rate": "resp_rate",
    "oxygen saturation": "spo2",
    "shock_index": "shock_index",
}
NOMBRES_MEDIDAS = ["perm_ent", "spec_ent", "svd_ent", "hjorth_mob", "hjorth_comp",
                   "zerocross", "petrosian_fd", "katz_fd", "higuchi_fd", "dfa"]
MIN_PUNTOS = 20


def _cargar_antropy():
    """Importa antropy bajo demanda para no frenar el arranque de la app, sin silenciar su ausencia."""
    import antropy as ant

    return ant


def _complexity_measures(x, ant):
    hjorth = ant.hjorth_params(x)
    return [
        ant.perm_entropy(x, normalize=True),
        ant.spectral_entropy(x, sf=100, method="welch", normalize=True),
        ant.svd_entropy(x, normalize=True),
        hjorth[0],
        hjorth[1],
        ant.num_zerocross(x - x.mean(), normalize=True),  # serie centrada para mantener paridad con el entrenamiento
        ant.petrosian_fd(x),
        ant.katz_fd(x),
        ant.higuchi_fd(x),
        ant.detrended_fluctuation(x),
    ]


def _complejidad_segura(x, ant):
    if len(x) < MIN_PUNTOS or np.ptp(x) == 0:
        return [np.nan] * len(NOMBRES_MEDIDAS)
    try:
        return [v if np.isfinite(v) else np.nan for v in _complexity_measures(x, ant)]
    except Exception:
        return [np.nan] * len(NOMBRES_MEDIDAS)


def construir_variables(data: pd.DataFrame) -> pd.DataFrame:
    """Devuelve una fila por icustay con las 158 variables (sin imputar ni escalar)."""
    data = data.drop(columns=[c for c in ("day", "height", "mortality") if c in data.columns]).drop_duplicates()
    data = data.copy()

    # Limpieza
    sis_menor_dia = data["systolic BP"] < data["diastolic BP"]
    data.loc[sis_menor_dia, ["systolic BP", "diastolic BP"]] = np.nan
    for col, (lo, hi) in LIMITES.items():
        fuera = data[col].notna() & ((data[col] < lo) | (data[col] > hi))
        data.loc[fuera, col] = np.nan
    data["shock_index"] = data["heart rate"] / data["systolic BP"]

    # Agregación por estancia
    agregaciones = {"age": ("age", "first"), "gender": ("gender", "first"), "weight": ("weight", "first")}
    for col, nombre in VARIABLES_TIEMPO.items():
        for est in ESTADISTICOS:
            agregaciones[f"{nombre}_{est}"] = (col, est)
    agregaciones["n_registros"] = ("hours", "size")
    por_icustay = data.groupby("icustay")
    estancias = por_icustay.agg(**agregaciones).reset_index()
    mediciones = por_icustay[list(VARIABLES_TIEMPO)].count().reset_index(drop=True)
    for col, nombre in VARIABLES_TIEMPO.items():
        estancias.loc[(mediciones[col] == 1).values, f"{nombre}_std"] = 0.0

    # Ventanas de 12 h
    data = data.sort_values(["icustay", "hours"]).reset_index(drop=True)
    primeras = data[data["hours"] <= VENTANA_HORAS].groupby("icustay")
    ultimas = data[data["hours"] > 48 - VENTANA_HORAS].groupby("icustay")
    ventanas = pd.DataFrame(index=estancias["icustay"])
    for col, nombre in SENALES_VENTANA.items():
        for est in ["mean", "min", "max"]:
            ventanas[f"{nombre}_ult12_{est}"] = ultimas[col].agg(est)
        ventanas[f"{nombre}_cambio"] = ventanas[f"{nombre}_ult12_mean"] - primeras[col].mean()
    ventanas["gcs_ultimo"] = data.groupby("icustay")["glasgow coma scale"].last()
    estancias = estancias.merge(ventanas, left_on="icustay", right_index=True, how="left")

    # Complejidad (antropy): se importa fuera del try/except para no silenciar su ausencia
    ant = _cargar_antropy()
    filas = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for icustay, serie in data.groupby("icustay", sort=False)[list(SENALES_COMPLEJIDAD)]:
            fila = {"icustay": icustay}
            for col, nombre in SENALES_COMPLEJIDAD.items():
                valores = _complejidad_segura(serie[col].dropna().to_numpy(dtype=float), ant)
                for medida, v in zip(NOMBRES_MEDIDAS, valores):
                    fila[f"{nombre}_{medida}"] = v
            filas.append(fila)
    estancias = estancias.merge(pd.DataFrame(filas), on="icustay", how="left")

    # Indicadores de dato faltante y formato
    estancias["falta_ph"] = estancias["ph_mean"].isna().astype(int)
    estancias["falta_gcs"] = estancias["gcs_min"].isna().astype(int)
    estancias["falta_peso"] = estancias["weight"].isna().astype(int)
    estancias["falta_temperatura"] = estancias["temperature_mean"].isna().astype(int)
    estancias["falta_glucosa"] = estancias["glucose_mean"].isna().astype(int)
    estancias["falta_signos_vitales"] = estancias["heart_rate_mean"].isna().astype(int)
    estancias["falta_ult12"] = estancias["heart_rate_ult12_mean"].isna().astype(int)
    estancias["gender_2"] = (estancias["gender"] == 2).astype(int)
    estancias["n_registros_log"] = np.log1p(estancias["n_registros"])
    return estancias.drop(columns=["gender", "n_registros"])
