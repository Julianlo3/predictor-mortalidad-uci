"""Carga del modelo y cálculo del riesgo.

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


def cargar_modelo(ruta: Path = RUTA_MODELO):
    return joblib.load(ruta)


def columnas_del_modelo(modelo) -> list[str]:
    """Nombres y orden exactos de las 158 variables con que se entrenó el modelo."""
    return list(modelo.feature_names_in_)


def nivel_de_riesgo(probabilidad: np.ndarray) -> np.ndarray:
    bajo, alto = CORTES_RIESGO
    return np.select([probabilidad < bajo, probabilidad < alto], [NIVELES[0], NIVELES[1]], default=NIVELES[2])


def predecir(modelo, X: pd.DataFrame) -> pd.DataFrame:
    """Probabilidad calibrada, nivel de riesgo y alerta para cada fila de X (ya validada)."""
    probabilidad = modelo.predict_proba(X[columnas_del_modelo(modelo)])[:, 1]
    return pd.DataFrame({
        "probabilidad": probabilidad,
        "nivel_riesgo": nivel_de_riesgo(probabilidad),
        "alerta": probabilidad >= UMBRAL_ALERTA,
    }, index=X.index)
