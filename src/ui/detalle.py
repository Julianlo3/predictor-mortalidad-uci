"""Pestaña «Detalle de un paciente»: probabilidad frente a umbrales, contexto individual y variables clave."""
import plotly.graph_objects as go
import streamlit as st

from src.detalle import (
    MORTALIDAD_POR_NIVEL,
    construir_opciones_pacientes,
    formato_porcentaje,
    resumen_contexto_paciente,
    tabla_variables_detalle,
)
from src.modelo import CORTES_RIESGO, NIVELES, UMBRAL_ALERTA
from src.ui.comunes import COLORES


def crear_grafico_riesgo(probabilidad: float, nivel: str, alerta: bool) -> go.Figure:
    """Gráfico horizontal responsive de probabilidad frente a cortes de riesgo y umbral de alerta."""
    p_pct = 100.0 * float(probabilidad)
    alerta_pct = 100.0 * UMBRAL_ALERTA

    fig = go.Figure()
    bandas = [(0.0, 100.0 * CORTES_RIESGO[0]), (100.0 * CORTES_RIESGO[0], 100.0 * CORTES_RIESGO[1]), (100.0 * CORTES_RIESGO[1], 100.0)]
    for (ini, fin), n in zip(bandas, NIVELES):
        fig.add_shape(
            type="rect",
            x0=ini,
            x1=fin,
            y0=0.18,
            y1=0.82,
            fillcolor=COLORES[n],
            opacity=0.18,
            line_width=0,
        )

    for corte in CORTES_RIESGO:
        fig.add_shape(
            type="line",
            x0=100.0 * corte,
            x1=100.0 * corte,
            y0=0.18,
            y1=0.82,
            line=dict(color="#94A3B8", width=1, dash="dash"),
        )

    # Etiquetas de zonas en la franja superior, con anclajes que evitan solapamiento en pantallas angostas
    fig.add_annotation(
        x=0.5, y=1.08, xanchor="left", yanchor="bottom",
        text="Bajo", showarrow=False, font=dict(color=COLORES["Bajo"], size=12),
    )
    fig.add_annotation(
        x=20.0, y=1.08, xanchor="center", yanchor="bottom",
        text="Medio", showarrow=False, font=dict(color=COLORES["Medio"], size=12),
    )
    fig.add_annotation(
        x=65.0, y=1.08, xanchor="center", yanchor="bottom",
        text="Alto", showarrow=False, font=dict(color=COLORES["Alto"], size=12),
    )

    # Línea y etiqueta del umbral de alerta separada debajo de la barra para no chocar con el punto ni las zonas
    fig.add_shape(
        type="line",
        x0=alerta_pct,
        x1=alerta_pct,
        y0=0.05,
        y1=0.92,
        line=dict(color="#475569", width=1.8, dash="dot"),
    )
    fig.add_annotation(
        x=alerta_pct,
        y=-0.04,
        xanchor="left",
        yanchor="top",
        text=f"Alerta: {formato_porcentaje(UMBRAL_ALERTA)}",
        showarrow=False,
        font=dict(color="#475569", size=11),
    )

    if p_pct < 8.0:
        pos_texto = "middle right"
    elif p_pct > 92.0:
        pos_texto = "middle left"
    else:
        pos_texto = "top center"

    etiqueta_p = formato_porcentaje(probabilidad)
    estado_alerta = "con alerta" if alerta else "sin alerta"
    fig.add_trace(go.Scatter(
        x=[p_pct],
        y=[0.5],
        mode="markers+text",
        text=[etiqueta_p],
        textposition=pos_texto,
        textfont=dict(size=13, color="#1B263B"),
        marker=dict(size=16, color=COLORES[nivel], line=dict(color="white", width=2)),
        hovertemplate=f"<b>{etiqueta_p}</b> · Riesgo {nivel.lower()} ({estado_alerta})<extra></extra>",
        showlegend=False,
    ))

    fig.update_layout(
        height=205,
        margin=dict(l=8, r=8, t=22, b=36),
        yaxis=dict(visible=False, range=[-0.38, 1.38], fixedrange=True),
        xaxis=dict(
            range=[0, 100],
            ticksuffix=" %",
            title="Probabilidad de fallecer",
            fixedrange=True,
        ),
        plot_bgcolor="white",
    )
    return fig


def _estilo_estado_detalle(estado: str) -> str:
    if estado in ("Fuera del rango", "Fuera de dominio (< 15)"):
        return "color: #C0392B; font-weight: 600"
    if estado == "Truncada a 90":
        return "color: #E08A1E; font-weight: 600"
    if estado == "Sin dato":
        return "color: gray"
    return ""


def render_tab_detalle() -> None:
    pred = st.session_state.get("pred")
    if pred is None:
        st.info("Primero ingrese los datos o cargue los ejemplos en la pestaña «Evaluar pacientes».")
        return

    X = st.session_state["X"]
    meta = st.session_state.get("meta")

    opciones = construir_opciones_pacientes(pred)
    posiciones = [pos for pos, _ in opciones]
    etiquetas_por_pos = dict(opciones)
    etiqueta_sel = "Paciente (ordenado de mayor a menor probabilidad)" if len(pred) > 1 else "Paciente"
    pos = st.selectbox(
        etiqueta_sel,
        posiciones,
        format_func=lambda i: etiquetas_por_pos[i],
    )

    fila = pred.iloc[pos]
    fila_x = X.iloc[pos]
    fila_meta = meta.iloc[pos] if (meta is not None and len(meta) == len(pred)) else None
    p, nivel, alerta = float(fila["probabilidad"]), str(fila["nivel_riesgo"]), bool(fila["alerta"])

    ctx = resumen_contexto_paciente(fila_x, fila, fila_meta)

    c1, c2 = st.columns([3, 2])
    with c1:
        st.plotly_chart(
            crear_grafico_riesgo(p, nivel, alerta),
            use_container_width=True,
            config={"displayModeBar": False},
        )
    with c2:
        st.metric("Probabilidad estimada", formato_porcentaje(p))
        st.markdown(
            f"**Nivel de riesgo:** <span style='color:{COLORES[nivel]};font-weight:700'>{nivel}</span>",
            unsafe_allow_html=True,
        )
        st.markdown(f"**Alerta (≥ {formato_porcentaje(UMBRAL_ALERTA)}):** {'Sí' if alerta else 'No'}")
        st.caption(
            f"En el grupo de prueba del proyecto falleció el {MORTALIDAD_POR_NIVEL[nivel]} "
            "de los pacientes de este nivel."
        )
    st.caption(ctx.zona_riesgo_texto)

    st.markdown("#### Contexto de los datos del paciente")
    m1, m2, m3 = st.columns(3)
    m1.metric(
        "Registros en 48 h",
        str(ctx.n_registros) if ctx.n_registros is not None else "—",
        help="Número de registros temporales válidos en las primeras 48 horas usados para calcular las 158 variables.",
    )
    m2.metric(
        "Ventana cubierta",
        ctx.cobertura_horas,
        help="Hora mínima y máxima con registros válidos dentro de las primeras 48 horas en UCI.",
    )
    ayuda_vars = "Cantidad de variables clave de la tabla inferior con al menos un valor calculado."
    if ctx.variables_medidas is not None:
        ayuda_vars += f" Señales clínicas originales medidas tras limpieza: {ctx.variables_medidas} de {ctx.total_variables_clinicas}."
    m3.metric(
        "Variables clave con dato",
        f"{ctx.variables_detalle_disponibles} / {ctx.total_variables_detalle}",
        help=ayuda_vars,
    )

    for aviso in ctx.avisos:
        if aviso.nivel == "warning":
            st.warning(aviso.texto)
        else:
            st.info(aviso.texto)

    st.markdown("#### Valores calculados del paciente en las variables más importantes del modelo")
    st.caption(
        "Estas son las variables que más pesan en el modelo en general (importancia por permutación). "
        "La tabla muestra los valores calculados a partir de las mediciones por hora del paciente al lado de un rango "
        "de referencia clínico general. **No explica por qué el modelo dio esta probabilidad**: el modelo combina las "
        "158 variables internas."
    )
    detalle = tabla_variables_detalle(fila_x, ctx)
    # Tabla estática: el texto se ajusta en varias líneas en pantallas angostas en lugar de cortarse
    st.table(
        detalle.style.hide(axis="index").map(_estilo_estado_detalle, subset=["Estado"])
    )
