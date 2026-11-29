"""Página de inicio: hero visual, flujo de uso, escala de umbrales y resumen del estudio."""
import streamlit as st

from src.modelo import CORTES_RIESGO, UMBRAL_ALERTA
from src.referencias import AVISO
from src.ui.comunes import cargar_lote_ejemplo, ir_a, obtener_modelo, porcentaje
from src.ui.estilos import (
    franja_aviso,
    hero_inicio,
    tarjeta_kpi,
    tarjeta_nivel_riesgo,
    tarjeta_paso,
)
from src.ui.graficos_svg import svg_escala_umbrales, svg_ilustracion_uci


def render_inicio() -> None:
    hero_inicio(
        kicker="Universidad del Cauca · Inteligencia de Datos",
        titulo="Predictor de mortalidad en UCI",
        subtitulo=(
            "Estimación académica de la probabilidad de mortalidad intrahospitalaria a partir de las mediciones "
            "clínicas registradas durante las primeras 48 horas en la Unidad de Cuidados Intensivos."
        ),
        chips=("21.139 estancias · MIMIC-III", "Ventana horaria 0–48 h", "158 características · SHAP"),
        svg_art=svg_ilustracion_uci(),
    )

    a1, a2, a3 = st.columns([1.15, 1.45, 1.1])
    if a1.button("Ir al predictor", type="primary", icon=":material/monitoring:", use_container_width=True):
        ir_a("predictor")
    if a2.button(
        "Probar con 12 casos de ejemplo",
        type="secondary",
        icon=":material/science:",
        use_container_width=True,
    ):
        if cargar_lote_ejemplo(obtener_modelo()):
            ir_a("predictor")
    if a3.button("Consultar variables", type="tertiary", icon=":material/table_chart:", use_container_width=True):
        ir_a("variables")

    st.markdown("### :material/route: Cómo utilizar la aplicación")
    c1, c2, c3 = st.columns(3)
    with c1:
        tarjeta_paso(
            "01",
            "Ingrese o cargue pacientes",
            "Registre mediciones por hora manualmente (uno o varios pacientes) o suba un archivo CSV compatible con MIMIC-III.",
        )
    with c2:
        tarjeta_paso(
            "02",
            "Revise el resumen del lote",
            "Consulte la probabilidad calibrada, filtre por nivel de riesgo o alerta y descargue los resultados en CSV.",
        )
    with c3:
        tarjeta_paso(
            "03",
            "Inspeccione cada paciente",
            "Explore qué señales aumentaron o redujeron el riesgo estimado y compárelas con rangos fisiológicos de UCI.",
        )

    st.markdown("### :material/tune: Criterios de riesgo y desempeño base")
    izq, der = st.columns([3, 2])
    with izq:
        with st.container(border=True):
            st.markdown("**Escala de clasificación y umbral de alerta**")
            st.html(svg_escala_umbrales())
            tarjeta_nivel_riesgo(
                "Riesgo bajo",
                f"< {porcentaje(CORTES_RIESGO[0])}",
                "Sin alerta",
                "3,8 %",
                acento="#2E8B57",
                fondo="#EEF8F2",
            )
            tarjeta_nivel_riesgo(
                "Riesgo medio",
                f"{porcentaje(CORTES_RIESGO[0])} – {porcentaje(CORTES_RIESGO[1])}",
                f"Alerta desde {porcentaje(UMBRAL_ALERTA)}",
                "18,5 %",
                acento="#E08A1E",
                fondo="#FEF6EB",
            )
            tarjeta_nivel_riesgo(
                "Riesgo alto",
                f"≥ {porcentaje(CORTES_RIESGO[1])}",
                "Siempre con alerta",
                "51,1 %",
                acento="#C0392B",
                fondo="#FDF0EE",
            )
    with der:
        with st.container(border=True):
            st.markdown("**Cifras de evaluación en prueba**")
            k1, k2 = st.columns(2)
            with k1:
                tarjeta_kpi("ROC-AUC", "0,835", "Discriminación", acento="#0F6CBD", colorear_valor=True)
            with k2:
                tarjeta_kpi("AUPRC", "0,494", "3,7× sobre azar", acento="#0B5CAD", colorear_valor=True)
            st.markdown("")
            st.markdown(
                "- **Cohorte:** 21.139 estancias adultas (3.171 en prueba).\n"
                "- **Mortalidad base:** 13,2 %.\n"
                "- **Algoritmo:** HistGradientBoosting calibrado (sigmoide).\n"
                "- **Metodología:** CRISP-DM."
            )
            if st.button("Ver desempeño y limitaciones", type="tertiary", icon=":material/analytics:"):
                ir_a("modelo")

    franja_aviso(AVISO)
