"""Página de inicio: presentación del proyecto, flujo de uso, criterios de riesgo y accesos directos."""
import pandas as pd
import streamlit as st

from src.modelo import CORTES_RIESGO, UMBRAL_ALERTA
from src.referencias import AVISO
from src.ui.comunes import cargar_lote_ejemplo, ir_a, obtener_modelo, porcentaje
from src.ui.estilos import encabezado_pagina, franja_aviso


def render_inicio() -> None:
    encabezado_pagina(
        "Universidad del Cauca · Inteligencia de Datos",
        "Predictor de mortalidad en UCI",
        "Estimación académica de la probabilidad de mortalidad intrahospitalaria a partir de las mediciones "
        "clínicas registradas durante las primeras 48 horas en la Unidad de Cuidados Intensivos.",
    )

    a1, a2, a3 = st.columns([1.2, 1.4, 1.1])
    if a1.button("Ir al predictor", type="primary", use_container_width=True):
        ir_a("predictor")
    if a2.button("Probar con 12 casos de ejemplo", type="secondary", use_container_width=True):
        if cargar_lote_ejemplo(obtener_modelo()):
            ir_a("predictor")
    if a3.button("Consultar variables", type="tertiary", use_container_width=True):
        ir_a("variables")

    st.markdown("### Cómo utilizar la aplicación")
    c1, c2, c3 = st.columns(3)
    with c1:
        with st.container(border=True):
            st.markdown("**1. Ingrese o cargue pacientes**")
            st.caption(
                "Registre mediciones por hora manualmente (uno o varios pacientes) o suba un archivo CSV "
                "compatible con las columnas de MIMIC-III."
            )
    with c2:
        with st.container(border=True):
            st.markdown("**2. Revise el resumen del lote**")
            st.caption(
                "Consulte la probabilidad calibrada, filtre por nivel de riesgo o alerta y descargue los "
                "resultados resumidos o detallados en formato CSV."
            )
    with c3:
        with st.container(border=True):
            st.markdown("**3. Inspeccione cada paciente**")
            st.caption(
                "Analice qué señales aumentaron o redujeron el riesgo estimado, revise la calidad de los datos "
                "y compare cada variable con rangos fisiológicos habituales en UCI."
            )

    st.markdown("### Criterios de clasificación y resumen del estudio")
    izq, der = st.columns([3, 2])
    with izq:
        with st.container(border=True):
            st.markdown("**Niveles de riesgo y umbral de alerta**")
            tabla_criterios = pd.DataFrame([
                {"Nivel": "Bajo", "Probabilidad": f"< {porcentaje(CORTES_RIESGO[0])}", "Alerta": "No", "Mortalidad en prueba": "3,8 %"},
                {"Nivel": "Medio (sin alerta)", "Probabilidad": f"{porcentaje(CORTES_RIESGO[0])} – {porcentaje(UMBRAL_ALERTA)}", "Alerta": "No", "Mortalidad en prueba": "18,5 % (nivel medio)"},
                {"Nivel": "Medio (con alerta)", "Probabilidad": f"{porcentaje(UMBRAL_ALERTA)} – {porcentaje(CORTES_RIESGO[1])}", "Alerta": "Sí", "Mortalidad en prueba": "18,5 % (nivel medio)"},
                {"Nivel": "Alto", "Probabilidad": f"≥ {porcentaje(CORTES_RIESGO[1])}", "Alerta": "Sí", "Mortalidad en prueba": "51,1 %"},
            ])
            st.table(tabla_criterios.style.hide(axis="index"))
            st.caption(
                f"La alerta se activa a partir de {porcentaje(UMBRAL_ALERTA)} (dentro del riesgo medio) para "
                "alcanzar al menos un 70 % de sensibilidad en la detección de fallecimientos."
            )
    with der:
        with st.container(border=True):
            st.markdown("**Resumen del modelo**")
            k1, k2 = st.columns(2)
            k1.metric("ROC-AUC", "0,835")
            k2.metric("AUPRC", "0,494")
            st.markdown(
                "- **Datos de entrenamiento:** 21.139 estancias adultas (MIMIC-III).\n"
                "- **Mortalidad base de la cohorte:** 13,2 %.\n"
                "- **Modelo:** HistGradientBoosting calibrado sobre 158 características derivadas automáticamente.\n"
                "- **Metodología:** CRISP-DM."
            )
            if st.button("Ver desempeño y limitaciones", type="tertiary"):
                ir_a("modelo")

    franja_aviso(AVISO)
