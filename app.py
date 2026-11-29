"""Predictor de mortalidad en UCI — aplicación académica en Streamlit."""
import streamlit as st

from src.modelo import CORTES_RIESGO, UMBRAL_ALERTA, cargar_modelo
from src.referencias import AVISO
from src.ui.comunes import porcentaje
from src.ui.detalle import render_tab_detalle
from src.ui.evaluar import render_tab_evaluar
from src.ui.sobre_modelo import render_tab_sobre_modelo

st.set_page_config(page_title="Predictor de mortalidad en UCI", page_icon="🏥", layout="wide")


@st.cache_resource
def obtener_modelo():
    return cargar_modelo()


st.title("Predictor de mortalidad en UCI")
st.caption(
    "Probabilidad de fallecer durante la hospitalización a partir de las mediciones clínicas de las primeras 48 horas "
    "en la Unidad de Cuidados Intensivos, con clasificación en riesgo bajo, medio o alto."
)
st.warning(AVISO, icon="⚠️")

with st.sidebar:
    st.header("Cómo se clasifica")
    st.markdown(
        f"- **Riesgo bajo:** probabilidad menor a {porcentaje(CORTES_RIESGO[0])}\n"
        f"- **Riesgo medio:** de {porcentaje(CORTES_RIESGO[0])} a {porcentaje(CORTES_RIESGO[1])}\n"
        f"- **Riesgo alto:** {porcentaje(CORTES_RIESGO[1])} o más\n"
        f"- **Alerta:** probabilidad de {porcentaje(UMBRAL_ALERTA)} o más"
    )
    st.caption(
        "Umbrales fijados con el grupo de validación en la Fase 4 del proyecto. La mortalidad general de los datos de "
        "entrenamiento es 13,2 %. La alerta empieza dentro del riesgo medio: un paciente de riesgo medio con "
        "probabilidad menor a 14,2 % no recibe alerta."
    )
    st.divider()
    st.markdown(
        "**Modelo:** HistGradientBoosting calibrado (método sigmoide), 158 variables internas calculadas "
        "automáticamente desde las series por hora. Datos: MIMIC-III, 21.139 estancias."
    )

tab_evaluar, tab_detalle, tab_modelo = st.tabs(["Evaluar pacientes", "Detalle de un paciente", "Sobre el modelo"])

with tab_evaluar:
    render_tab_evaluar(obtener_modelo())

with tab_detalle:
    render_tab_detalle(obtener_modelo())

with tab_modelo:
    render_tab_sobre_modelo()
