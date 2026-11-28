"""Pestaña «Sobre el modelo»: desempeño en prueba, importancia global y limitaciones."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.referencias import IMPORTANCIA, LIMITACIONES, METRICAS_PRUEBA, NIVELES_PRUEBA


def render_tab_sobre_modelo() -> None:
    st.subheader("Qué hace el modelo")
    st.markdown(
        "A partir de las mediciones clínicas por hora de las primeras 48 horas en UCI (signos vitales, glucosa, pH, "
        "escala de Glasgow, edad, género y peso), la aplicación calcula automáticamente las **158 variables internas** "
        "(promedios, mínimos, máximos, desviación estándar, ventanas de las últimas 12 horas, cambios temporales, "
        "índice de shock, medidas de complejidad no lineal e indicadores de dato faltante) y estima la probabilidad de "
        "que el paciente fallezca durante la hospitalización. Se eligió HistGradientBoosting entre seis técnicas, "
        "siguiendo la metodología CRISP-DM."
    )

    st.subheader("Desempeño en el grupo de prueba (3.171 estancias, 419 fallecidos)")
    st.dataframe(
        pd.DataFrame(METRICAS_PRUEBA, columns=["Métrica", "Valor", "Qué significa"]),
        use_container_width=True,
        hide_index=True,
    )
    st.dataframe(
        pd.DataFrame(
            NIVELES_PRUEBA,
            columns=["Nivel", "Pacientes de cada 100", "Mortalidad del nivel", "Parte de todos los fallecidos"],
        ),
        use_container_width=True,
        hide_index=True,
    )
    st.caption("El 11 % de los pacientes que el modelo pone en riesgo alto reúne el 44 % de los fallecidos.")

    st.subheader("Variables más influyentes")
    imp = pd.DataFrame(IMPORTANCIA, columns=["variable", "importancia"]).iloc[::-1]
    fig = go.Figure(go.Bar(x=imp["importancia"], y=imp["variable"], orientation="h", marker_color="#0F6CBD"))
    fig.update_layout(
        height=450,
        margin=dict(l=10, r=10, t=10, b=40),
        plot_bgcolor="white",
        xaxis_title="Cuánto empeora el AUPRC si se desordena la variable",
    )
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Limitaciones")
    st.markdown("\n".join(f"- {t}" for t in LIMITACIONES))
