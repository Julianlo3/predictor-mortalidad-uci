"""Constantes visuales, rutas y utilidades compartidas de sesión para la interfaz."""
from pathlib import Path

import pandas as pd
import streamlit as st

from src.modelo import columnas_del_modelo, predecir
from src.series import procesar_series

RAIZ = Path(__file__).resolve().parents[2]
EJEMPLO_SERIES = RAIZ / "data" / "ejemplo_series_sinteticas.csv"
PLANTILLA_SERIES = RAIZ / "data" / "plantilla_series_horarias.csv"
COLORES = {"Bajo": "#2E8B57", "Medio": "#E08A1E", "Alto": "#C0392B"}


def porcentaje(p: float) -> str:
    return f"{100 * p:.1f} %".replace(".", ",")


def limpiar_resultado() -> None:
    for clave in ("X", "pred", "origen"):
        st.session_state.pop(clave, None)


def evaluar_series_y_guardar(modelo, df: pd.DataFrame, origen: str) -> None:
    """Ejecuta el pipeline de Fase 3 + predicción y guarda resultado, avisos y errores en sesión."""
    with st.spinner("Calculando las 158 variables internas del modelo a partir de las mediciones por hora…"):
        r = procesar_series(df, columnas_del_modelo(modelo))
    st.session_state["errores"] = r.errores
    st.session_state["avisos"] = r.avisos
    if r.valido:
        st.session_state["X"] = r.variables
        st.session_state["pred"] = predecir(modelo, r.variables)
        st.session_state["origen"] = origen
    else:
        limpiar_resultado()
