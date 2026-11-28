"""Carga de series por hora en el formato del dataset original (una fila por momento de registro).

La app calcula por su cuenta todo lo que el modelo necesita (promedio, mínimo, máximo, desviación, últimas 12 h,
cambio, medidas de complejidad e indicadores de dato faltante) con el mismo código de la Fase 3.
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src.caracteristicas import construir_variables

# Columnas del dataset original y su descripción (también se usan en la ayuda de la interfaz)
COLUMNAS_SERIE = {
    "hours": "Horas desde el ingreso a la UCI (0 a 48)",
    "heart rate": "Frecuencia cardiaca (latidos por minuto)",
    "systolic BP": "Presión arterial sistólica (mmHg)",
    "diastolic BP": "Presión arterial diastólica (mmHg)",
    "mean BP": "Presión arterial media (mmHg)",
    "respiratory rate": "Frecuencia respiratoria (respiraciones por minuto)",
    "oxygen saturation": "Saturación de oxígeno, SpO₂ (%)",
    "temperature": "Temperatura corporal (°C)",
    "glucose": "Glucosa en sangre (mg/dL)",
    "pH": "pH de la sangre",
    "glasgow coma scale": "Escala de Glasgow, nivel de conciencia (3 a 15)",
    "age": "Edad en años (igual en todas las filas del paciente)",
    "gender": "Género: 1 o 2, con la misma codificación del dataset original",
    "weight": "Peso en kg (basta con registrarlo una vez)",
}
MEDICIONES = ["heart rate", "systolic BP", "diastolic BP", "mean BP", "respiratory rate", "oxygen saturation",
              "temperature", "glucose", "pH", "glasgow coma scale"]
COLUMNAS_ID = ("id_paciente", "icustay")
MAX_FILAS = 200_000
MAX_PACIENTES = 2000


@dataclass
class ResultadoSeries:
    variables: pd.DataFrame | None = None   # una fila por paciente con las 158 variables
    errores: list[str] = field(default_factory=list)
    avisos: list[str] = field(default_factory=list)


def procesar_series(df: pd.DataFrame, columnas_modelo: list[str]) -> ResultadoSeries:
    r = ResultadoSeries()
    if df.empty:
        r.errores.append("El archivo no tiene filas.")
        return r
    if len(df) > MAX_FILAS:
        r.errores.append(f"El archivo tiene {len(df):,} filas; el máximo es {MAX_FILAS:,}.")
        return r

    faltan = [c for c in ("hours", "age", "gender") if c not in df.columns]
    if faltan:
        r.errores.append("Faltan columnas obligatorias: " + ", ".join(faltan) + ". Use la plantilla de series por hora.")
        return r
    presentes = [c for c in MEDICIONES if c in df.columns]
    if not presentes:
        r.errores.append("El archivo no tiene ninguna medición (frecuencia cardiaca, presiones, temperatura, etc.).")
        return r
    no_estan = [c for c in MEDICIONES + ["weight"] if c not in df.columns]
    if no_estan:
        r.avisos.append("No vienen estas columnas y se toman como no medidas: " + ", ".join(no_estan) + ".")

    datos = df.copy()
    col_id = next((c for c in COLUMNAS_ID if c in datos.columns), None)
    if col_id is None:
        datos["icustay"] = "Paciente 1"
        r.avisos.append("No hay columna «id_paciente»: todas las filas se toman como un solo paciente.")
    else:
        datos["icustay"] = datos[col_id].astype(str)
    for c in MEDICIONES + ["weight"]:
        if c not in datos.columns:
            datos[c] = np.nan

    numericas = ["hours", "age", "gender"] + MEDICIONES + ["weight"]
    convertidas = datos[numericas].apply(pd.to_numeric, errors="coerce")
    texto = (convertidas.isna() & datos[numericas].notna()).sum()
    texto = texto[texto > 0]
    if len(texto):
        r.errores.append("Hay valores que no son números en: " + ", ".join(texto.index) + ".")
        return r
    datos[numericas] = convertidas

    if datos["hours"].isna().any():
        r.errores.append("Todas las filas deben tener el valor de «hours».")
        return r
    fuera = (datos["hours"] < 0) | (datos["hours"] > 48)
    if fuera.any():
        r.avisos.append(f"Se descartaron {int(fuera.sum())} filas fuera de las primeras 48 horas: el modelo solo "
                        "usa ese periodo.")
        datos = datos[~fuera]
        if datos.empty:
            r.errores.append("No quedan filas dentro de las primeras 48 horas.")
            return r

    pacientes = datos.groupby("icustay")
    if pacientes.ngroups > MAX_PACIENTES:
        r.errores.append(f"El archivo tiene {pacientes.ngroups:,} pacientes; el máximo es {MAX_PACIENTES:,}.")
        return r
    for c, nombre in (("age", "la edad"), ("gender", "el género")):
        if pacientes[c].nunique().gt(1).any():
            r.errores.append(f"Cada paciente debe tener un solo valor para {nombre} en todas sus filas.")
        if pacientes[c].count().eq(0).any():
            r.errores.append(f"Hay pacientes sin {nombre}.")
    if datos["gender"].notna().any() and not datos["gender"].dropna().isin([1, 2]).all():
        r.errores.append("El género debe ser 1 o 2, como en el dataset original.")
    if r.errores:
        return r

    # Completar edad, género y peso en todas las filas del paciente (en el dataset original se repiten)
    for c in ("age", "gender", "weight"):
        datos[c] = pacientes[c].transform("first")

    variables = construir_variables(datos[["icustay", "hours", "age", "gender", "weight"] + MEDICIONES])
    pocas = variables["n_registros_log"] < np.log1p(20)
    if pocas.any():
        r.avisos.append(f"{int(pocas.sum())} paciente(s) tienen menos de 20 registros; algunas medidas de complejidad "
                        "no se pueden calcular y quedan como faltantes, igual que en el entrenamiento.")
    variables = variables.set_index("icustay")
    variables.index.name = "id_paciente"
    r.variables = variables[columnas_modelo]
    return r
