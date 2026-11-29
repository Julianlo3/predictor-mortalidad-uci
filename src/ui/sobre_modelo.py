"""Página «Sobre el modelo»: KPIs, concentración de riesgo, importancia global traducida y limitaciones."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.explicabilidad import describir_variable
from src.modelo import CORTES_RIESGO, UMBRAL_ALERTA
from src.referencias import AVISO, IMPORTANCIA, LIMITACIONES, METRICAS_PRUEBA, NIVELES_PRUEBA
from src.ui.comunes import porcentaje
from src.ui.estilos import encabezado_pagina, franja_aviso, tarjeta_kpi, tarjeta_limitacion

_TITULOS_LIMITACIONES = (
    "Un solo hospital",
    "Tasa de falsas alarmas",
    "Fallecidos en riesgo bajo",
    "Dependencia de Glasgow",
    "Cortes académicos",
    "Margen de sensibilidad",
    "Pocos registros",
    "Formulario aproximado",
)


def crear_grafico_concentracion_riesgo() -> go.Figure:
    """Compara el porcentaje de pacientes frente al porcentaje de fallecidos concentrados en cada nivel."""
    niveles = ["Bajo (< 10 %)", "Medio (10–30 %)", "Alto (≥ 30 %)"]
    pct_pacientes = [61, 28, 11]
    pct_fallecidos = [17, 39, 44]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        name="% de pacientes",
        x=niveles,
        y=pct_pacientes,
        marker_color="#CBD5E1",
        text=[f"{v} %" for v in pct_pacientes],
        textposition="outside",
        textfont=dict(size=11, color="#334155"),
    ))
    fig.add_trace(go.Bar(
        name="% de fallecimientos",
        x=niveles,
        y=pct_fallecidos,
        marker_color=["#2E8B57", "#E08A1E", "#C0392B"],
        text=[f"{v} %" for v in pct_fallecidos],
        textposition="outside",
        textfont=dict(size=11, color="#182433"),
    ))
    fig.update_layout(
        barmode="group",
        height=295,
        margin=dict(l=8, r=8, t=22, b=36),
        plot_bgcolor="white",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        yaxis=dict(range=[0, 74], ticksuffix=" %", gridcolor="#F1F5F9", fixedrange=True),
        xaxis=dict(fixedrange=True),
    )
    return fig


def render_sobre_modelo() -> None:
    encabezado_pagina(
        "Referencia técnica",
        "Sobre el modelo",
        "Desempeño evaluado en la cohorte de prueba de MIMIC-III, concentración del riesgo, importancia global y limitaciones.",
    )

    st.markdown(
        "A partir de las mediciones por hora de las primeras 48 horas en UCI, la aplicación deriva 158 características "
        "y estima la probabilidad de fallecimiento intrahospitalario mediante un clasificador **HistGradientBoosting** "
        "calibrado (método sigmoide), seleccionado entre seis algoritmos bajo la metodología CRISP-DM."
    )

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        tarjeta_kpi("ROC-AUC", "0,835", "Discriminación global", acento="#0F6CBD", colorear_valor=True)
    with k2:
        tarjeta_kpi("AUPRC", "0,494", "3,7× sobre el azar (0,132)", acento="#0B5CAD", colorear_valor=True)
    with k3:
        tarjeta_kpi("Sensibilidad", "0,714", "299 de 419 fallecimientos", acento="#2E8B57", colorear_valor=True)
    with k4:
        tarjeta_kpi("Puntaje de Brier", "0,089", "Calibración (base: 0,115)", acento="#475569")

    st.markdown("### :material/bar_chart: Desempeño en la cohorte de prueba (3.171 estancias, 419 fallecimientos)")
    t1, t2 = st.columns([1.15, 1.0])
    with t1:
        st.markdown("**Métricas globales**")
        st.dataframe(
            pd.DataFrame(METRICAS_PRUEBA, columns=["Métrica", "Valor", "Interpretación"]),
            use_container_width=True,
            hide_index=True,
        )
        st.markdown("**Estratificación por nivel de riesgo**")
        st.dataframe(
            pd.DataFrame(
                NIVELES_PRUEBA,
                columns=["Nivel", "Pacientes (%)", "Mortalidad", "Fallecidos (%)"],
            ),
            use_container_width=True,
            hide_index=True,
        )
    with t2:
        with st.container(border=True):
            st.markdown("**Concentración de fallecimientos por nivel**")
            st.plotly_chart(
                crear_grafico_concentracion_riesgo(),
                use_container_width=True,
                config={"displayModeBar": False},
            )
            st.caption(
                f"El 11 % clasificado en riesgo alto concentra el 44 % de los fallecimientos. "
                f"Cortes: {porcentaje(CORTES_RIESGO[0])} y {porcentaje(CORTES_RIESGO[1])}; "
                f"alerta desde {porcentaje(UMBRAL_ALERTA)}."
            )

    st.markdown("### :material/leaderboard: Variables con mayor importancia global")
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

    st.markdown("### :material/report_problem: Limitaciones conocidas")
    for i in range(0, len(LIMITACIONES), 3):
        cols_lim = st.columns(3)
        for j, texto in enumerate(LIMITACIONES[i : i + 3]):
            idx = i + j
            titulo_lim = _TITULOS_LIMITACIONES[idx] if idx < len(_TITULOS_LIMITACIONES) else f"Limitación {idx + 1}"
            with cols_lim[j]:
                tarjeta_limitacion(titulo_lim, texto)

    franja_aviso(AVISO)


render_tab_sobre_modelo = render_sobre_modelo
