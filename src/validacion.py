"""Validación del archivo que sube el usuario antes de pasarlo al modelo.

El modelo se entrenó con los datos SIN rellenar ni escalar de la Fase 3 (X_*_sin_imputar.csv). Si alguien sube datos
escalados o con columnas en otro orden, el modelo igual devolvería un número, pero sin sentido. Por eso se revisan
los nombres, los tipos y que los valores clave estén en rangos fisiológicos posibles.
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

MAX_FILAS = 5000
COLUMNAS_ID = ("id_paciente", "icustay", "id")

BINARIAS = ("gender_2", "falta_ph", "falta_gcs", "falta_peso", "falta_temperatura", "falta_glucosa",
            "falta_signos_vitales", "falta_ult12")

# Límites fisiológicos de la Fase 3: un valor fuera de ellos no pudo salir del pipeline de entrenamiento.
LIMITES = {
    "age": (15, 100),
    "weight": (15, 400),
    "heart_rate_mean": (20, 250),
    "systolic_bp_mean": (40, 300),
    "diastolic_bp_mean": (20, 200),
    "mean_bp_mean": (30, 220),
    "resp_rate_mean": (4, 80),
    "temperature_mean": (25, 45),
    "spo2_mean": (30, 100),
    "glucose_mean": (10, 1000),
    "ph_mean": (6.5, 7.8),
    "gcs_mean": (3, 15),
    "gcs_ultimo": (3, 15),
}


@dataclass
class Resultado:
    datos: pd.DataFrame | None = None
    errores: list[str] = field(default_factory=list)
    avisos: list[str] = field(default_factory=list)

    @property
    def valido(self) -> bool:
        return not self.errores and self.datos is not None


def validar(df: pd.DataFrame, columnas_modelo: list[str]) -> Resultado:
    r = Resultado()
    if df.empty:
        r.errores.append("El archivo no tiene filas.")
        return r
    if len(df) > MAX_FILAS:
        r.errores.append(f"El archivo tiene {len(df):,} filas; el máximo es {MAX_FILAS:,}.")
        return r

    # Identificador del paciente (opcional)
    col_id = next((c for c in COLUMNAS_ID if c in df.columns), None)
    if col_id:
        ids = df[col_id].astype(str)
        if ids.duplicated().any():
            r.avisos.append(f"Hay identificadores repetidos en «{col_id}»; se muestran tal cual.")
    else:
        ids = pd.Series([f"Paciente {i + 1}" for i in range(len(df))])
        r.avisos.append("No se encontró una columna «id_paciente»; los pacientes se numeran en orden.")

    faltan = [c for c in columnas_modelo if c not in df.columns]
    if faltan:
        muestra = ", ".join(faltan[:8]) + (" …" if len(faltan) > 8 else "")
        r.errores.append(f"Faltan {len(faltan)} de las {len(columnas_modelo)} columnas del modelo: {muestra}. "
                         "Use la plantilla de la aplicación.")
        return r
    sobran = [c for c in df.columns if c not in columnas_modelo and c != col_id]
    if sobran:
        r.avisos.append(f"Se ignoran {len(sobran)} columnas que el modelo no usa: {', '.join(map(str, sobran[:5]))}"
                        + (" …" if len(sobran) > 5 else ""))

    X = df[columnas_modelo].apply(pd.to_numeric, errors="coerce")
    texto = (X.isna() & df[columnas_modelo].notna()).sum()
    texto = texto[texto > 0]
    if len(texto):
        r.errores.append("Hay valores que no son números en: " + ", ".join(texto.index[:8]) + ".")
        return r
    if np.isinf(X.to_numpy(dtype=float)).any():
        r.errores.append("Hay valores infinitos en el archivo.")
        return r

    # ¿Datos escalados? Con media 0 y desviación 1 la edad y la presión quedarían cerca de 0.
    if X["age"].median() < 5 or X["systolic_bp_mean"].median() < 5:
        r.errores.append("Los valores parecen estar escalados o estandarizados (por ejemplo, edades cercanas a 0). "
                         "El modelo necesita los valores originales, sin rellenar ni escalar.")
        return r

    for c in BINARIAS:
        malos = X[c].notna() & ~X[c].isin([0, 1])
        if malos.any():
            r.errores.append(f"La columna «{c}» solo puede valer 0 o 1.")
    if r.errores:
        return r

    fuera = []
    for c, (lo, hi) in LIMITES.items():
        n = int((X[c].notna() & ((X[c] < lo) | (X[c] > hi))).sum())
        if n:
            fuera.append(f"{c} ({n})")
    if fuera:
        r.avisos.append("Algunos valores están fuera de los rangos fisiológicos usados en el entrenamiento, así que "
                        "la predicción de esos pacientes es poco confiable: " + ", ".join(fuera) + ".")

    sin_datos = X.isna().all(axis=1)
    if sin_datos.any():
        r.errores.append(f"{int(sin_datos.sum())} fila(s) no tienen ningún valor.")
        return r

    X.index = ids.values
    X.index.name = "id_paciente"
    r.datos = X
    return r
