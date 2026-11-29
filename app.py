"""Predictor de mortalidad en UCI — aplicación académica multipágina en Streamlit."""
import streamlit as st

from src.modelo import CORTES_RIESGO, UMBRAL_ALERTA
from src.ui.comunes import (
    asegurar_estado_sesion,
    limpiar_resultado,
    obtener_modelo,
    porcentaje,
    registrar_paginas,
)
from src.ui.detalle import render_detalle
from src.ui.estilos import aplicar_estilos
from src.ui.evaluar import render_predictor
from src.ui.inicio import render_inicio
from src.ui.sobre_modelo import render_sobre_modelo
from src.ui.variables import render_variables

st.set_page_config(
    page_title="Predictor de mortalidad en UCI",
    layout="wide",
)

aplicar_estilos()
asegurar_estado_sesion()


def _pagina_inicio() -> None:
    render_inicio()


def _pagina_predictor() -> None:
    render_predictor(obtener_modelo())


def _pagina_detalle() -> None:
    render_detalle(obtener_modelo())


def _pagina_variables() -> None:
    render_variables()


def _pagina_modelo() -> None:
    render_sobre_modelo()


paginas = {
    "inicio": st.Page(_pagina_inicio, title="Inicio", icon=":material/home:", url_path="inicio", default=True),
    "predictor": st.Page(_pagina_predictor, title="Predictor", icon=":material/monitoring:", url_path="predictor"),
    "detalle": st.Page(_pagina_detalle, title="Detalle y explicabilidad", icon=":material/person_search:", url_path="detalle"),
    "variables": st.Page(_pagina_variables, title="Variables y formatos", icon=":material/table_chart:", url_path="variables"),
    "modelo": st.Page(_pagina_modelo, title="Sobre el modelo", icon=":material/analytics:", url_path="modelo"),
}
registrar_paginas(paginas)

pagina_actual = st.navigation(
    {
        "Evaluación": [paginas["inicio"], paginas["predictor"], paginas["detalle"]],
        "Referencia": [paginas["variables"], paginas["modelo"]],
    }
)

with st.sidebar:
    st.divider()
    pred = st.session_state.get("pred")
    if pred is not None:
        n_total = len(pred)
        n_alerta = int(pred["alerta"].sum())
        st.markdown(
            f"<div class='uci-sidebar-meta'><strong>Lote activo:</strong> {n_total} "
            f"paciente{'s' if n_total != 1 else ''} · {n_alerta} con alerta</div>",
            unsafe_allow_html=True,
        )
        st.button("Limpiar resultados", type="tertiary", on_click=limpiar_resultado)
    else:
        st.caption("Sin evaluación activa en sesión.")

    with st.expander("Cortes de riesgo y alerta", expanded=False):
        st.markdown(
            f"- **Bajo:** < {porcentaje(CORTES_RIESGO[0])}\n"
            f"- **Medio:** {porcentaje(CORTES_RIESGO[0])} – {porcentaje(CORTES_RIESGO[1])}\n"
            f"- **Alto:** ≥ {porcentaje(CORTES_RIESGO[1])}\n"
            f"- **Alerta:** ≥ {porcentaje(UMBRAL_ALERTA)}"
        )
        st.caption("Mortalidad base de la cohorte de entrenamiento: 13,2 %.")

    st.markdown(
        "<div class='uci-sidebar-meta'>Universidad del Cauca · Inteligencia de Datos<br>"
        "Uso académico, no clínico.</div>",
        unsafe_allow_html=True,
    )

pagina_actual.run()
