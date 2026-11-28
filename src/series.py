"""Carga y validación de series por hora en el formato del dataset original (una fila por momento de registro).

Tanto el modo de carga por CSV como el formulario manual pasan por este módulo: la aplicación calcula por su cuenta
las 158 variables internas del modelo (promedio, mínimo, máximo, desviación estándar, ventanas de 12 h, índice de
shock, medidas de complejidad e indicadores de dato faltante) con el mismo código de la Fase 3.
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src.caracteristicas import LIMITES, MIN_PUNTOS, construir_variables
from src.modelo import verificar_matriz_modelo

# Columnas del dataset original usadas para el modelado (en el mismo orden del dataset original)
COLUMNAS_SERIE = {
    "hours": "Horas desde el ingreso a la UCI (0 a 48)",
    "diastolic BP": "Presión arterial diastólica (mmHg)",
    "glasgow coma scale": "Escala de coma de Glasgow (entero de 3 a 15)",
    "glucose": "Glucosa en sangre (mg/dL)",
    "heart rate": "Frecuencia cardíaca (latidos/min)",
    "mean BP": "Presión arterial media (mmHg)",
    "oxygen saturation": "Saturación de oxígeno, SpO₂ (%)",
    "respiratory rate": "Frecuencia respiratoria (resp/min)",
    "systolic BP": "Presión arterial sistólica (mmHg)",
    "temperature": "Temperatura corporal (°C)",
    "age": "Edad en años (si es mayor a 90 se trunca a 90, igual que en el entrenamiento)",
    "gender": "Género: 1 o 2, con la codificación del dataset original",
    "pH": "pH sanguíneo",
    "weight": "Peso en kg (opcional; basta con registrarlo en una fila)",
}

MEDICIONES = [
    "heart rate",
    "systolic BP",
    "diastolic BP",
    "mean BP",
    "respiratory rate",
    "oxygen saturation",
    "temperature",
    "glucose",
    "pH",
    "glasgow coma scale",
]

ORDEN_EJEMPLOS = ["icustay"] + list(COLUMNAS_SERIE)
ORDEN_PLANTILLA = [
    "icustay",
    "hours",
    "diastolic BP",
    "glasgow coma scale",
    "glucose",
    "heart rate",
    "mean BP",
    "oxygen saturation",
    "respiratory rate",
    "systolic BP",
    "temperature",
    "age",
    "gender",
    "height",
    "pH",
    "weight",
    "day",
    "mortality",
]
COLUMNAS_ID = ("icustay", "id_paciente", "id")
COLUMNAS_DATASET_IGNORADAS = ("day", "height", "mortality")
PISTAS_PREAGREGADO = ("heart_rate_mean", "gcs_ultimo", "gender_2", "n_registros_log", "shock_index_mean")

EDAD_MAX_ENTRENAMIENTO = 90.0
EDAD_MIN_ADULTO = 15.0
MAX_FILAS = 200_000
MAX_PACIENTES = 2000


@dataclass
class ResultadoSeries:
    variables: pd.DataFrame | None = None   # una fila por paciente con las 158 variables internas
    errores: list[str] = field(default_factory=list)
    avisos: list[str] = field(default_factory=list)

    @property
    def valido(self) -> bool:
        return not self.errores and self.variables is not None


def leer_csv_series(fuente) -> tuple[pd.DataFrame | None, str | None]:
    """Lee un CSV detectando desalineaciones entre el número de encabezados y el de columnas en las filas."""
    try:
        df = pd.read_csv(fuente)
    except Exception as e:
        return None, f"No se pudo leer el archivo como CSV: {e}"

    if isinstance(df.index, pd.MultiIndex) or (df.index.name is not None and not isinstance(df.index, pd.RangeIndex)):
        extra = df.index.nlevels
        total_fila = len(df.columns) + extra
        return None, (
            f"Las filas del archivo tienen más columnas ({total_fila}) que el encabezado ({len(df.columns)}). "
            "Verifique que cada fila coincida con el encabezado del archivo (use la plantilla de 18 columnas del "
            "dataset original)."
        )
    return df, None


def _normalizar_id(serie: pd.Series) -> pd.Series:
    """Formatea identificadores evitando sufijos '.0' cuando icustay llega como flotante (ej. 282372.0 -> '282372')."""
    if pd.api.types.is_float_dtype(serie):
        es_entero = serie.notna() & np.isclose(serie, np.round(serie))
        salida = serie.astype(str).str.strip()
        salida.loc[es_entero] = serie.loc[es_entero].round().astype("Int64").astype(str)
        return salida
    return serie.astype(str).str.strip()


def _avisar_limpieza_fisiologica(datos: pd.DataFrame, avisos: list[str]) -> None:
    """Informa al usuario antes de que construir_variables convierta en NaN los valores inválidos."""
    sis_menor_dia = datos["systolic BP"].notna() & datos["diastolic BP"].notna() & (
        datos["systolic BP"] < datos["diastolic BP"]
    )
    n_pres = int(sis_menor_dia.sum())
    if n_pres:
        avisos.append(
            f"Se descartaron {n_pres} registro(s) de presión donde la sistólica era menor que la diastólica "
            "(quedan como no medidos)."
        )

    fuera_rango = []
    for col, (lo, hi) in LIMITES.items():
        if col not in datos.columns:
            continue
        serie = datos[col]
        if col in ("systolic BP", "diastolic BP") and n_pres:
            serie = serie.mask(sis_menor_dia)
        n = int((serie.notna() & ((serie < lo) | (serie > hi))).sum())
        if n:
            fuera_rango.append(f"{col} ({n})")
    if fuera_rango:
        avisos.append(
            "Se descartaron mediciones fuera de los rangos fisiológicos del entrenamiento (quedan como no medidas): "
            + ", ".join(fuera_rango)
            + "."
        )


def procesar_series(df: pd.DataFrame, columnas_modelo: list[str]) -> ResultadoSeries:
    r = ResultadoSeries()
    if df.empty:
        r.errores.append("El archivo no tiene filas.")
        return r
    if len(df) > MAX_FILAS:
        r.errores.append(f"El archivo tiene {len(df):,} filas; el máximo es {MAX_FILAS:,}.")
        return r

    # Limpieza suave de espacios accidentales al inicio/fin de nombres de columnas
    datos = df.copy()
    datos.columns = [str(c).strip() for c in datos.columns]

    # Detectar si el usuario subió por error un CSV ya resumido de 158 variables
    if "hours" not in datos.columns and any(c in datos.columns for c in PISTAS_PREAGREGADO):
        r.errores.append(
            "Este archivo parece contener variables ya resumidas o preprocesadas. Suba un archivo CSV con mediciones "
            "por hora en el formato del dataset original (puede descargar la plantilla en esta misma pestaña)."
        )
        return r

    faltan = [c for c in ("hours", "age", "gender") if c not in datos.columns]
    if faltan:
        r.errores.append(
            "Faltan columnas obligatorias: " + ", ".join(faltan) + ". Use la plantilla de series por hora."
        )
        return r

    presentes = [c for c in MEDICIONES if c in datos.columns]
    if not presentes:
        r.errores.append(
            "El archivo no tiene ninguna columna de medición clínica (frecuencia cardíaca, presiones, temperatura, etc.)."
        )
        return r

    col_id = next((c for c in COLUMNAS_ID if c in datos.columns), None)
    if col_id is None:
        datos["icustay"] = "Paciente 1"
        r.avisos.append("No se encontró columna de identificador (icustay / id_paciente): todas las filas se agrupan como un solo paciente.")
    else:
        if datos[col_id].isna().any() or datos[col_id].astype(str).str.strip().eq("").any():
            r.errores.append(f"Hay filas sin identificador en la columna «{col_id}».")
            return r
        datos["icustay"] = _normalizar_id(datos[col_id])

    # Avisar explícitamente por columnas del dataset original ignoradas (day, height, mortality) y otras extra
    ignoradas_dataset = [c for c in COLUMNAS_DATASET_IGNORADAS if c in datos.columns]
    if ignoradas_dataset:
        r.avisos.append(
            "Se aceptaron las columnas del dataset original ("
            + ", ".join(ignoradas_dataset)
            + "), pero no se tendrán en cuenta para el modelado."
        )
    permitidas = set(COLUMNAS_SERIE) | set(COLUMNAS_ID) | set(COLUMNAS_DATASET_IGNORADAS) | {"icustay"}
    otras_extra = [c for c in datos.columns if c not in permitidas]
    if otras_extra:
        muestra = ", ".join(otras_extra[:6]) + (" …" if len(otras_extra) > 6 else "")
        r.avisos.append(f"Se ignorarán columnas adicionales que no usa el modelo: {muestra}.")

    no_estan = [c for c in MEDICIONES + ["weight"] if c not in datos.columns]
    if no_estan:
        r.avisos.append("No vienen estas columnas y se toman como no medidas: " + ", ".join(no_estan) + ".")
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
    if np.isinf(convertidas.to_numpy(dtype=float)).any():
        r.errores.append("El archivo contiene valores infinitos.")
        return r
    datos[numericas] = convertidas

    if datos["hours"].isna().any():
        r.errores.append("Todas las filas deben tener el valor de «hours».")
        return r

    fuera_horas = (datos["hours"] < 0) | (datos["hours"] > 48)
    if fuera_horas.any():
        r.avisos.append(
            f"Se descartaron {int(fuera_horas.sum())} fila(s) fuera del intervalo de 0 a 48 horas: el modelo solo "
            "evalúa las primeras 48 horas en UCI."
        )
        datos = datos[~fuera_horas].copy()
        if datos.empty:
            r.errores.append("No quedan filas dentro de las primeras 48 horas (0 a 48).")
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
        r.errores.append("El género debe ser 1 o 2, según la codificación del dataset original.")
    if datos["age"].notna().any() and (datos["age"].dropna() <= 0).any():
        r.errores.append("La edad debe ser mayor a 0 años.")
    if r.errores:
        return r

    # Truncar edades > 90 a 90 (anonimización de MIMIC-III) y avisar si hay menores de 15 años
    edades_por_paciente = pacientes["age"].first()
    n_mayores_90 = int((edades_por_paciente > EDAD_MAX_ENTRENAMIENTO).sum())
    if n_mayores_90:
        datos.loc[datos["age"] > EDAD_MAX_ENTRENAMIENTO, "age"] = EDAD_MAX_ENTRENAMIENTO
        r.avisos.append(
            f"Se truncó la edad a 90 años en {n_mayores_90} paciente(s) con edad mayor a 90, igual que en los datos "
            "de entrenamiento (MIMIC-III)."
        )
    n_menores_15 = int((edades_por_paciente < EDAD_MIN_ADULTO).sum())
    if n_menores_15:
        r.avisos.append(
            f"{n_menores_15} paciente(s) tienen edad menor a 15 años; el modelo se entrenó con pacientes adultos de UCI."
        )

    # Completar edad, género y peso en todas las filas del paciente (como en el dataset original)
    pacientes = datos.groupby("icustay")
    for c in ("age", "gender", "weight"):
        datos[c] = pacientes[c].transform("first")

    _avisar_limpieza_fisiologica(datos, r.avisos)

    variables = construir_variables(datos[["icustay", "hours", "age", "gender", "weight"] + MEDICIONES])
    pocas = variables["n_registros_log"] < np.log1p(MIN_PUNTOS)
    if pocas.any():
        r.avisos.append(
            f"{int(pocas.sum())} paciente(s) tienen menos de {MIN_PUNTOS} registros en 48 h; las medidas de complejidad "
            "no lineal no se pueden calcular con tan pocos puntos y quedan como faltantes, igual que en el entrenamiento."
        )

    variables = variables.set_index("icustay")
    variables.index.name = "icustay"
    variables = variables[columnas_modelo]

    errores_contrato = verificar_matriz_modelo(variables, columnas_modelo)
    if errores_contrato:
        r.errores.extend(errores_contrato)
        return r

    r.variables = variables
    return r
