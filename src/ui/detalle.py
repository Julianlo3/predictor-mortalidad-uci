"""Pestaña «Detalle de un paciente»: probabilidad frente a umbrales y variables clínicas clave."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.modelo import CORTES_RIESGO, NIVELES, UMBRAL_ALERTA
from src.referencias import VARIABLES_DETALLE
from src.ui.comunes import COLORES, porcentaje


def render_tab_detalle() -> None:
    pred = st.session_state.get("pred")
    if pred is None:
        st.info("Primero ingrese los datos o cargue los ejemplos en la pestaña «Evaluar pacientes».")
        return

    X = st.session_state["X"]
    indices = list(range(len(pred)))
    etiquetas = [str(idx) for idx in pred.index]
    pos = st.selectbox("Paciente", indices, format_func=lambda i: etiquetas[i])

    fila = pred.iloc[pos]
    fila_x = X.iloc[pos]
    p, nivel = float(fila["probabilidad"]), str(fila["nivel_riesgo"])

    c1, c2 = st.columns([3, 2])
    with c1:
        fig = go.Figure()
        for (ini, fin), n in zip([(0, CORTES_RIESGO[0]), CORTES_RIESGO, (CORTES_RIESGO[1], 1)], NIVELES):
            fig.add_shape(
                type="rect", x0=100 * ini, x1=100 * fin, y0=0, y1=1,
                fillcolor=COLORES[n], opacity=0.18, line_width=0,
            )
            fig.add_annotation(
                x=100 * (ini + fin) / 2 if n != "Alto" else 65, y=1.15, text=n,
                showarrow=False, font=dict(color=COLORES[n], size=12),
            )
        fig.add_vline(
            x=100 * UMBRAL_ALERTA, line_dash="dot", line_color="gray",
            annotation_text="umbral de alerta", annotation_position="bottom right",
        )
        fig.add_trace(go.Scatter(
            x=[100 * p], y=[0.5], mode="markers+text", text=[porcentaje(p)],
            textposition="top center", marker=dict(size=18, color=COLORES[nivel]),
            showlegend=False,
        ))
        fig.update_layout(
            height=190, margin=dict(l=10, r=10, t=30, b=30),
            yaxis=dict(visible=False, range=[0, 1.3]),
            xaxis=dict(range=[0, 100], ticksuffix=" %", title="Probabilidad de fallecer"),
            plot_bgcolor="white",
        )
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        st.metric("Probabilidad estimada", porcentaje(p))
        st.markdown(
            f"**Nivel de riesgo:** <span style='color:{COLORES[nivel]};font-weight:700'>{nivel}</span>",
            unsafe_allow_html=True,
        )
        st.markdown(f"**Alerta:** {'Sí' if bool(fila['alerta']) else 'No'}")
        mortalidad = {"Bajo": "3,8 %", "Medio": "18,5 %", "Alto": "51,1 %"}[nivel]
        st.caption(f"En el grupo de prueba del proyecto falleció el {mortalidad} de los pacientes de este nivel.")

    st.markdown("#### Valores calculados del paciente en las variables más importantes del modelo")
    st.caption(
        "Estas son las variables que más pesan en el modelo en general (importancia por permutación). "
        "La tabla muestra los valores calculados a partir de las mediciones por hora del paciente al lado de un rango "
        "de referencia clínico general. **No explica por qué el modelo dio esta probabilidad**: el modelo combina las "
        "158 variables internas."
    )
    filas = []
    for var, (desc, rango, unidad) in VARIABLES_DETALLE.items():
        v = fila_x[var]
        if pd.isna(v):
            estado, valor = "Sin dato", "—"
        else:
            decimales = 2 if var in ("shock_index_ult12_max", "ph_min") else (0 if var == "gcs_ultimo" else 1)
            valor = f"{float(v):.{decimales}f}".replace(".", ",") + (f" {unidad}" if unidad else "")
            estado = "—" if rango is None else ("Dentro del rango" if rango[0] <= float(v) <= rango[1] else "Fuera del rango")
        filas.append({
            "Variable": desc,
            "Valor": valor,
            "Referencia": "—" if rango is None else f"{rango[0]} – {rango[1]} {unidad}".strip().replace(".", ","),
            "Estado": estado,
        })
    detalle = pd.DataFrame(filas)
    st.table(
        detalle.style.hide(axis="index").map(
            lambda s: "color: #C0392B; font-weight: 600" if s == "Fuera del rango"
            else ("color: gray" if s == "Sin dato" else ""),
            subset=["Estado"],
        )
    )
    if pd.isna(fila_x["gcs_ultimo"]):
        st.warning(
            "Este paciente no tiene escala de Glasgow registrada. En el proyecto, el modelo fue mucho menos preciso "
            "en estos casos (AUPRC de 0,329 frente a 0,596 con Glasgow)."
        )
