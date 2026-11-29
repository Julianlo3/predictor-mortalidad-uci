"""Página «Sobre el modelo»: desempeño en prueba, estratificación, importancia global y limitaciones."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.explicabilidad import describir_variable
from src.modelo import CORTES_RIESGO, UMBRAL_ALERTA
from src.referencias import AVISO, IMPORTANCIA, LIMITACIONES, METRICAS_PRUEBA, NIVELES_PRUEBA
from src.ui.comunes import porcentaje
from src.ui.estilos import encabezado_pagina, franja_aviso


def render_sobre_modelo() -> None:
    encabezado_pagina(
        "Referencia técnica",
        "Sobre el modelo",
        "Desempeño evaluado en la cohorte de prueba de MIMIC-III, importancia global de variables y limitaciones conocidas.",
    )

    st.markdown(
        "A partir de las mediciones por hora de las primeras 48 horas en UCI, la aplicación deriva 158 características "
        "y estima la probabilidad de fallecimiento intrahospitalario mediante un clasificador **HistGradientBoosting** "
        "calibrado (método sigmoide), seleccionado entre seis algoritmos bajo la metodología CRISP-DM."
    )

    k1, k2, k3, k4 = st.columns(4)
    for col, titulo, valor in (
        (k1, "ROC-AUC", "0,835"),
        (k2, "AUPRC", "0,494"),
        (k3, "Sensibilidad", "0,714"),
        (k4, "Puntaje de Brier", "0,089"),
    ):
        with col:
            with st.container(border=True):
                st.metric(titulo, valor)

    st.markdown("### Desempeño en la cohorte de prueba (3.171 estancias, 419 fallecimientos)")
    t1, t2 = st.columns([1.25, 1.0])
    with t1:
        st.markdown("**Métricas globales**")
        st.dataframe(
            pd.DataFrame(METRICAS_PRUEBA, columns=["Métrica", "Valor", "Interpretación"]),
            use_container_width=True,
            hide_index=True,
        )
    with t2:
        st.markdown("**Estratificación por nivel de riesgo**")
        st.dataframe(
            pd.DataFrame(
                NIVELES_PRUEBA,
                columns=["Nivel", "Pacientes (%)", "Mortalidad", "Fallecidos (%)"],
            ),
            use_container_width=True,
            hide_index=True,
        )
        st.caption(
            f"El 11 % clasificado en riesgo alto concentra el 44 % de los fallecimientos. "
            f"Los cortes son {porcentaje(CORTES_RIESGO[0])} y {porcentaje(CORTES_RIESGO[1])}, "
            f"con alerta desde {porcentaje(UMBRAL_ALERTA)}."
        )

    st.markdown("### Variables con mayor importancia global")
    st.caption(
        "Importancia por permutación medida sobre el conjunto de validación. Representa el peso promedio en toda "
        "la cohorte; para conocer qué influyó en un paciente concreto, consulte «Detalle y explicabilidad»."
    )
    filas_imp = [
        {
            "variable_cruda": var,
            "etiqueta": describir_variable(var).etiqueta,
            "importancia": val,
        }
        for var, val in IMPORTANCIA
    ]
    imp = pd.DataFrame(filas_imp).iloc[::-1]
    fig = go.Figure(go.Bar(
        x=imp["importancia"],
        y=imp["etiqueta"],
        orientation="h",
        marker_color="#0F6CBD",
        customdata=imp["variable_cruda"],
        hovertemplate="<b>%{y}</b><br>Variable interna: %{customdata}<br>Caída en AUPRC: %{x:.4f}<extra></extra>",
    ))
    fig.update_layout(
        height=440,
        margin=dict(l=8, r=16, t=10, b=42),
        plot_bgcolor="white",
        xaxis=dict(
            title="Caída en AUPRC al permutar la variable",
            gridcolor="#F1F5F9",
            fixedrange=True,
        ),
        yaxis=dict(automargin=True, fixedrange=True),
    )
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    st.markdown("### Limitaciones")
    st.markdown("\n".join(f"- {texto}" for texto in LIMITACIONES))

    franja_aviso(AVISO)


# Alias de compatibilidad
render_tab_sobre_modelo = render_sobre_modelo
