"""Formulario manual de un paciente basado en tabla editable de registros por hora.

El usuario ingresa únicamente los datos demográficos del paciente y sus mediciones clínicas originales a lo largo de
las primeras 48 horas (mínimo 3 registros temporales; se permiten celdas vacías/nulas). El resultado se convierte al
mismo formato del dataset original y se procesa con src/series.py + src/caracteristicas.py, garantizando que todas las
variables internas (promedios, mínimos, máximos, desviación, ventanas de 12 h, índice de shock, complejidad e
indicadores de faltante) se calculen de forma exacta tras la carga.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.series import MEDICIONES

HORAS_INICIALES = (1.0, 12.0, 24.0, 36.0, 48.0)
MIN_REGISTROS_FORMULARIO = 3


@dataclass(frozen=True)
class ColumnaFormulario:
    columna_dataset: str
    etiqueta: str
    unidad: str
    rango_normal: str
    descripcion: str
    min_val: float
    max_val: float
    step: float
    formato: str
    es_entero: bool = False


ESPECIFICACION_TABLA: tuple[ColumnaFormulario, ...] = (
    ColumnaFormulario(
        "hours", "Hora (0–48)", "h", "0 – 48 h",
        "Horas transcurridas desde el ingreso a la UCI (0 a 48). Obligatoria en cada fila con datos.",
        0.0, 48.0, 0.5, "%.1f",
    ),
    ColumnaFormulario(
        "heart rate", "FC (lpm)", "lpm", "60 – 100 lpm",
        "Frecuencia cardíaca en latidos por minuto. Puede dejarse vacía si no se midió en esa hora.",
        20.0, 250.0, 1.0, "%.1f",
    ),
    ColumnaFormulario(
        "systolic BP", "PAS (mmHg)", "mmHg", "90 – 140 mmHg",
        "Presión arterial sistólica (máxima) en mmHg. Debe ser mayor o igual a PAD. Se aceptan nulos.",
        40.0, 300.0, 1.0, "%.1f",
    ),
    ColumnaFormulario(
        "diastolic BP", "PAD (mmHg)", "mmHg", "60 – 90 mmHg",
        "Presión arterial diastólica (mínima) en mmHg. Se aceptan nulos.",
        20.0, 200.0, 1.0, "%.1f",
    ),
    ColumnaFormulario(
        "mean BP", "PAM (mmHg)", "mmHg", "70 – 105 mmHg",
        "Presión arterial media en mmHg. Se aceptan nulos.",
        30.0, 220.0, 1.0, "%.1f",
    ),
    ColumnaFormulario(
        "respiratory rate", "FR (rpm)", "rpm", "12 – 20 rpm",
        "Frecuencia respiratoria en respiraciones por minuto. Se aceptan nulos.",
        4.0, 80.0, 1.0, "%.1f",
    ),
    ColumnaFormulario(
        "oxygen saturation", "SpO₂ (%)", "%", "94 – 100 %",
        "Saturación de oxígeno en sangre (%). Se aceptan nulos.",
        30.0, 100.0, 0.5, "%.1f",
    ),
    ColumnaFormulario(
        "temperature", "Temp (°C)", "°C", "36,0 – 37,8 °C",
        "Temperatura corporal en grados Celsius. Se aceptan nulos.",
        25.0, 45.0, 0.1, "%.1f",
    ),
    ColumnaFormulario(
        "glucose", "Glucosa (mg/dL)", "mg/dL", "70 – 140 mg/dL",
        "Nivel de glucosa en sangre (mg/dL). Se aceptan nulos.",
        10.0, 1000.0, 1.0, "%.1f",
    ),
    ColumnaFormulario(
        "pH", "pH", "", "7,35 – 7,45",
        "pH sanguíneo. Se aceptan nulos.",
        6.5, 7.8, 0.01, "%.2f",
    ),
    ColumnaFormulario(
        "glasgow coma scale", "Glasgow (3–15)", "puntos", "13 – 15 puntos",
        "Escala de coma de Glasgow (entero de 3 a 15; 15 es normal). Es la variable más influyente; se aceptan nulos.",
        3, 15, 1, "%d", es_entero=True,
    ),
)

COLUMNAS_TABLA = [c.columna_dataset for c in ESPECIFICACION_TABLA]


def tabla_inicial_vacia() -> pd.DataFrame:
    """Crea la tabla guía de 5 momentos (horas 1, 12, 24, 36, 48) con mediciones vacías (nulas)."""
    datos = {c.columna_dataset: [np.nan] * len(HORAS_INICIALES) for c in ESPECIFICACION_TABLA}
    datos["hours"] = list(HORAS_INICIALES)
    return pd.DataFrame(datos, columns=COLUMNAS_TABLA)


def guia_variables_df() -> pd.DataFrame:
    """Tabla de referencia clínica para mostrar encima del editor del formulario."""
    return pd.DataFrame([
        {
            "Columna": c.etiqueta,
            "Variable clínica": c.descripcion.split(".")[0],
            "Nivel normal de referencia": c.rango_normal,
            "¿Acepta vacíos?": "No (obligatoria)" if c.columna_dataset == "hours" else "Sí",
        }
        for c in ESPECIFICACION_TABLA
    ])


def tabla_desde_serie_ejemplo(df_series: pd.DataFrame, id_paciente: str) -> tuple[dict, pd.DataFrame]:
    """Extrae datos demográficos y tabla horaria de un paciente de ejemplo desde el CSV de series."""
    col_id = "icustay" if "icustay" in df_series.columns else "id_paciente"
    sub = df_series[df_series[col_id].astype(str) == str(id_paciente)].copy()
    if sub.empty:
        raise ValueError(f"No se encontró el paciente de ejemplo «{id_paciente}».")
    sub = sub.sort_values("hours").reset_index(drop=True)
    pesos = sub["weight"].dropna()
    demograficos = {
        "id_paciente": f"{id_paciente} (ejemplo)",
        "age": float(sub["age"].dropna().iloc[0]),
        "gender": int(sub["gender"].dropna().iloc[0]),
        "weight": None if pesos.empty else float(pesos.iloc[0]),
    }
    tabla = sub.reindex(columns=COLUMNAS_TABLA).copy()
    return demograficos, tabla


def siguiente_id_manual(existentes: dict[str, dict]) -> str:
    """Genera un identificador único secuencial (PAC-01, PAC-02, …) cuando el usuario no escribe uno."""
    n = 1
    while f"PAC-{n:02d}" in existentes:
        n += 1
    return f"PAC-{n:02d}"


def guardar_paciente_manual(
    pacientes: dict[str, dict],
    id_paciente: str | None,
    age: float | None,
    gender: int | None,
    weight: float | None,
    tabla_horas: pd.DataFrame,
    editando_id: str | None = None,
) -> tuple[str | None, list[str]]:
    """Valida y guarda (o actualiza) un paciente en el diccionario de pacientes manuales."""
    id_limpio = (id_paciente or "").strip()
    if not id_limpio:
        id_limpio = editando_id if (editando_id and editando_id in pacientes) else siguiente_id_manual(pacientes)

    if id_limpio in pacientes and id_limpio != editando_id:
        return None, [
            f"Ya existe un paciente con identificador «{id_limpio}» en la lista. "
            "Use otro identificador o selecciónelo en la lista para editarlo."
        ]

    df_series, errores = construir_series_desde_formulario(id_limpio, age, gender, weight, tabla_horas)
    if errores:
        return None, errores

    tabla_limpia = df_series.reindex(columns=COLUMNAS_TABLA).reset_index(drop=True)
    registro = {
        "icustay": id_limpio,
        "age": float(age),
        "gender": int(gender),
        "weight": None if (weight is None or pd.isna(weight)) else float(weight),
        "tabla": tabla_limpia,
        "df_series": df_series,
    }
    if editando_id and editando_id != id_limpio:
        pacientes.pop(editando_id, None)
    pacientes[id_limpio] = registro
    return id_limpio, []


def resumen_pacientes_manuales(pacientes: dict[str, dict]) -> pd.DataFrame:
    """Tabla resumen de los pacientes guardados manualmente en la sesión."""
    return pd.DataFrame([
        {
            "icustay": p["icustay"],
            "Edad": p["age"],
            "Género": p["gender"],
            "Peso (kg)": "—" if p["weight"] is None else f"{p['weight']:.1f}".replace(".", ","),
            "Registros horarios": len(p["df_series"]),
        }
        for p in pacientes.values()
    ])


def combinar_pacientes_manuales(pacientes: dict[str, dict]) -> pd.DataFrame:
    """Combina los registros horarios de todos los pacientes manuales en un solo DataFrame."""
    if not pacientes:
        return pd.DataFrame()
    return pd.concat([p["df_series"] for p in pacientes.values()], ignore_index=True)


def construir_series_desde_formulario(
    id_paciente: str | None,
    age: float | None,
    gender: int | None,
    weight: float | None,
    tabla_horas: pd.DataFrame,
) -> tuple[pd.DataFrame | None, list[str]]:
    """Valida el formulario horario y construye un DataFrame en formato del dataset original."""
    errores: list[str] = []
    if age is None or pd.isna(age):
        errores.append("La edad del paciente es obligatoria.")
    elif float(age) <= 0:
        errores.append("La edad debe ser mayor a 0 años.")
    if gender not in (1, 2):
        errores.append("Seleccione el género del paciente (1 o 2).")

    if tabla_horas is None or tabla_horas.empty:
        errores.append(
            f"Ingrese al menos {MIN_REGISTROS_FORMULARIO} registros temporales en la tabla de mediciones."
        )
        return None, errores

    df = tabla_horas.reindex(columns=COLUMNAS_TABLA).copy()
    df = df.apply(pd.to_numeric, errors="coerce")

    tiene_medicion = df[MEDICIONES].notna().any(axis=1)
    # Filas que tienen al menos una medición clínica (se descartan filas guía sin datos)
    con_datos = df[tiene_medicion].copy()

    if con_datos["hours"].isna().any():
        errores.append("Todas las filas con mediciones deben incluir la hora del registro (0 a 48).")

    horas_validas = con_datos["hours"].dropna()
    if not horas_validas.empty and ((horas_validas < 0) | (horas_validas > 48)).any():
        errores.append("Todas las horas ingresadas deben estar entre 0 y 48.")

    if len(con_datos) < MIN_REGISTROS_FORMULARIO:
        errores.append(
            f"Debe ingresar al menos {MIN_REGISTROS_FORMULARIO} registros en la línea de tiempo (actualmente hay "
            f"{len(con_datos)} con mediciones). Puede agregar o editar filas en la tabla."
        )
    elif horas_validas.nunique() < MIN_REGISTROS_FORMULARIO and len(horas_validas) == len(con_datos):
        errores.append(
            f"Ingrese al menos {MIN_REGISTROS_FORMULARIO} momentos distintos (horas diferentes) para capturar la "
            "evolución temporal del paciente."
        )

    # Verificar que Glasgow sea entero cuando se ingresa
    gcs_vals = con_datos["glasgow coma scale"].dropna()
    if not gcs_vals.empty and not np.all(np.isclose(gcs_vals, np.round(gcs_vals))):
        errores.append("La escala de Glasgow debe ingresarse como número entero entre 3 y 15.")

    if errores:
        return None, errores

    nombre_paciente = (id_paciente or "").strip() or "Paciente del formulario"
    con_datos = con_datos.sort_values("hours").reset_index(drop=True)
    con_datos.insert(0, "icustay", nombre_paciente)
    con_datos["age"] = float(age)
    con_datos["gender"] = int(gender)
    con_datos["weight"] = np.nan if (weight is None or pd.isna(weight)) else float(weight)
    return con_datos, []
