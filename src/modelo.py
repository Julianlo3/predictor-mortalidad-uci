"""Carga del modelo, verificación del contrato de entrada y cálculo del riesgo.

Los umbrales son los que se fijaron en el conjunto de validación en la Fase 4 y se evaluaron en la Fase 5.
No se deben cambiar aquí: cualquier otro valor ya no correspondería a los resultados reportados.
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

RUTA_MODELO = Path(__file__).resolve().parents[1] / "models" / "modelo_final_calibrado.joblib"

UMBRAL_ALERTA = 0.142          # recall >= 70 % en validación (Fase 4)
CORTES_RIESGO = (0.10, 0.30)   # bajo < 10 %, medio 10-30 %, alto >= 30 % (Fase 4)
NIVELES = ("Bajo", "Medio", "Alto")
BINARIAS_MODELO = (
    "gender_2",
    "falta_ph",
    "falta_gcs",
    "falta_peso",
    "falta_temperatura",
    "falta_glucosa",
    "falta_signos_vitales",
    "falta_ult12",
)


def cargar_modelo(ruta: Path = RUTA_MODELO):
    return joblib.load(ruta)


def columnas_del_modelo(modelo) -> list[str]:
    """Nombres y orden exactos de las 158 variables con que se entrenó el modelo."""
    return list(modelo.feature_names_in_)


def verificar_matriz_modelo(X: pd.DataFrame, columnas: list[str]) -> list[str]:
    """Verificación interna de contrato sobre la matriz generada por el pipeline de Fase 3."""
    errores: list[str] = []
    if X.empty:
        return ["No hay pacientes para evaluar."]
    faltan = [c for c in columnas if c not in X.columns]
    if faltan:
        return [f"Error interno: faltan {len(faltan)} variables del modelo."]
    if X.index.duplicated().any():
        errores.append("Error interno: existen identificadores de paciente duplicados.")
    datos = X[columnas].to_numpy(dtype=float)
    if np.isinf(datos).any():
        errores.append("Se generaron valores infinitos al calcular las variables del modelo.")
    if np.isnan(datos).all(axis=1).any():
        errores.append("Hay al menos un paciente sin valores válidos para evaluar.")
    for c in BINARIAS_MODELO:
        malos = X[c].notna() & ~X[c].isin([0, 1])
        if malos.any():
            errores.append(f"La variable interna «{c}» contiene valores distintos de 0 o 1.")
    return errores


def nivel_de_riesgo(probabilidad: np.ndarray) -> np.ndarray:
    bajo, alto = CORTES_RIESGO
    return np.select([probabilidad < bajo, probabilidad < alto], [NIVELES[0], NIVELES[1]], default=NIVELES[2])


def predecir(modelo, X: pd.DataFrame) -> pd.DataFrame:
    """Probabilidad calibrada, nivel de riesgo y alerta para cada paciente en X."""
    columnas = columnas_del_modelo(modelo)
    errores = verificar_matriz_modelo(X, columnas)
    if errores:
        raise ValueError(" ".join(errores))
    probabilidad = modelo.predict_proba(X[columnas])[:, 1]
    return pd.DataFrame({
        "probabilidad": probabilidad,
        "nivel_riesgo": nivel_de_riesgo(probabilidad),
        "alerta": probabilidad >= UMBRAL_ALERTA,
    }, index=X.index)
