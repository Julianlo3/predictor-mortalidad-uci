"""Página «Detalle y explicabilidad»: riesgo individual, calidad de datos, SHAP y rangos UCI."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.detalle import (
    MORTALIDAD_POR_NIVEL,
    construir_opciones_pacientes,
    formato_numero_es,
    formato_porcentaje,
    resumen_contexto_paciente,
    tabla_variables_detalle,
)
from src.explicabilidad import (
    ExplicacionPaciente,
    comparar_rangos_clinicos,
    crear_explicador,
    explicar_paciente,
)
from src.exportacion import csv_detalle_paciente, sanitizar_nombre_archivo, serializar_csv_excel
from src.modelo import CORTES_RIESGO, NIVELES, UMBRAL_ALERTA
from src.ui.comunes import COLORES, cargar_lote_ejemplo, ir_a, obtener_modelo
from src.ui.estilos import badge_alerta, badge_riesgo, encabezado_pagina

COLOR_AUMENTA = "#C0392B"
COLOR_REDUCE = "#2E8B57"
COLOR_NEUTRO = "#64748B"


@st.cache_resource
def _obtener_explicador(_modelo):
    return crear_explicador(_modelo)


def _formato_shap_texto(valor: float) -> str:
    signo = "+" if valor > 0 else ("−" if valor < 0 else "")
    return f"{signo}{formato_numero_es(abs(valor), 2)}"


def _acortar_etiqueta(texto: str, max_len: int = 38) -> str:
    return texto if len(texto) <= max_len else texto[: max_len - 1].rstrip() + "…"


def crear_grafico_riesgo(probabilidad: float, nivel: str, alerta: bool) -> go.Figure:
    """Gráfico horizontal responsive de probabilidad frente a cortes de riesgo y umbral de alerta."""
    p_pct = 100.0 * float(probabilidad)
    alerta_pct = 100.0 * UMBRAL_ALERTA

    fig = go.Figure()
    bandas = [
        (0.0, 100.0 * CORTES_RIESGO[0]),
        (100.0 * CORTES_RIESGO[0], 100.0 * CORTES_RIESGO[1]),
        (100.0 * CORTES_RIESGO[1], 100.0),
    ]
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
        textfont=dict(size=13, color="#182433"),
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
            title="Probabilidad estimada de fallecer",
            fixedrange=True,
        ),
        plot_bgcolor="white",
    )
    return fig


def crear_grafico_shap(
    explicacion: ExplicacionPaciente,
    modo: str = "grupos",
    max_barras: int = 10,
) -> go.Figure:
    """Gráfico de barras divergentes SHAP agrupado por señal clínica o por variable individual."""
    if modo == "variables":
        base_df = explicacion.por_variable
        activos = base_df[base_df["abs_shap"] > 1e-6].head(max_barras)
        if activos.empty:
            activos = base_df.head(min(max_barras, len(base_df)))
        df = activos.iloc[::-1].reset_index(drop=True)
        etiquetas_y = [_acortar_etiqueta(f"{r['etiqueta']} ({r['valor_texto']})") for _, r in df.iterrows()]
        hovers = [
            (
                f"<b>{r['etiqueta']}</b><br>"
                f"Grupo: {r['grupo']}<br>"
                f"Valor del paciente: {r['valor_texto']}<br>"
                f"Contribución SHAP: {_formato_shap_texto(r['shap'])} ({r['direccion']})"
            )
            for _, r in df.iterrows()
        ]
    else:
        base_df = explicacion.por_grupo
        activos = base_df[base_df["abs_shap"] > 1e-6].head(max_barras)
        if activos.empty:
            activos = base_df.head(min(max_barras, len(base_df)))
        df = activos.iloc[::-1].reset_index(drop=True)
        etiquetas_y = df["grupo"].tolist()
        hovers = [
            (
                f"<b>{r['grupo']}</b> ({int(r['n_variables'])} indicadores)<br>"
                f"Contribución SHAP acumulada: {_formato_shap_texto(r['shap'])} ({r['direccion']})<br>"
                f"Principal: {r['principal_variable']} = {r['principal_valor']}"
            )
            for _, r in df.iterrows()
        ]

    valores_x = df["shap"].to_numpy(dtype=float)
    colores = [
        COLOR_AUMENTA if v > 0 else (COLOR_REDUCE if v < 0 else COLOR_NEUTRO)
        for v in valores_x
    ]
    textos = [_formato_shap_texto(v) for v in valores_x]
    max_abs = max(float(np.max(np.abs(valores_x))) if len(valores_x) else 0.1, 0.1)
    margen_x = max_abs * 1.32

    fig = go.Figure(go.Bar(
        x=valores_x,
        y=etiquetas_y,
        orientation="h",
        marker_color=colores,
        text=textos,
        textposition="outside",
        textfont=dict(size=11, color="#182433"),
        customdata=hovers,
        hovertemplate="%{customdata}<extra></extra>",
        cliponaxis=False,
    ))
    fig.add_vline(x=0.0, line_color="#475569", line_width=1.2)
    fig.update_layout(
        height=max(240, 34 * len(df) + 74),
        margin=dict(l=8, r=24, t=12, b=42),
        plot_bgcolor="white",
        xaxis=dict(
            range=[-margen_x, margen_x],
            title="← Reduce el riesgo  |  Contribución (SHAP)  |  Aumenta el riesgo →",
            zeroline=False,
            gridcolor="#F1F5F9",
            fixedrange=True,
        ),
        yaxis=dict(automargin=True, fixedrange=True),
        showlegend=False,
    )
    return fig


def crear_grafico_rangos_clinicos(df_rangos: pd.DataFrame) -> go.Figure:
    """Posición normalizada de las mediciones medidas frente a rangos fisiológicos habituales de UCI."""
    df = df_rangos.iloc[::-1].reset_index(drop=True)
    fig = go.Figure()

    fig.add_vrect(x0=0.0, x1=1.0, fillcolor=COLOR_REDUCE, opacity=0.14, line_width=0)
    fig.add_vline(x=0.0, line_dash="dash", line_color="#94A3B8", line_width=1)
    fig.add_vline(x=1.0, line_dash="dash", line_color="#94A3B8", line_width=1)

    for idx in range(len(df)):
        fig.add_shape(
            type="line",
            x0=-0.85,
            x1=1.85,
            y0=idx,
            y1=idx,
            line=dict(color="#E2E8F0", width=1.5),
            layer="below",
        )

    pos_x = df["pos_visual"].to_numpy(dtype=float)
    pos_y = np.arange(len(df))
    colores = [COLOR_REDUCE if e == "Dentro del rango" else COLOR_AUMENTA for e in df["estado"]]
    simbolos = ["diamond" if bool(rec) else "circle" for rec in df["recortado"]]
    posiciones_txt = ["middle left" if x >= 1.28 else "middle right" for x in pos_x]
    hovers = [
        (
            f"<b>{r['etiqueta']}</b><br>"
            f"Valor del paciente: {r['valor_texto']}<br>"
            f"Referencia UCI: {r['rango_texto']}<br>"
            f"Estado: {r['desviacion']}"
        )
        for _, r in df.iterrows()
    ]

    fig.add_trace(go.Scatter(
        x=pos_x,
        y=pos_y,
        mode="markers+text",
        text=df["valor_texto"].tolist(),
        textposition=posiciones_txt,
        textfont=dict(size=11, color="#182433"),
        marker=dict(size=12, color=colores, symbol=simbolos, line=dict(color="white", width=1.8)),
        customdata=hovers,
        hovertemplate="%{customdata}<extra></extra>",
        showlegend=False,
    ))

    y_top = len(df) - 0.15
    fig.add_annotation(
        x=-0.45, y=y_top, yanchor="bottom", text="Bajo",
        showarrow=False, font=dict(size=11, color=COLOR_AUMENTA),
    )
    fig.add_annotation(
        x=0.50, y=y_top, yanchor="bottom", text="Normal (UCI)",
        showarrow=False, font=dict(size=11, color=COLOR_REDUCE),
    )
    fig.add_annotation(
        x=1.45, y=y_top, yanchor="bottom", text="Alto",
        showarrow=False, font=dict(size=11, color=COLOR_AUMENTA),
    )

    fig.update_layout(
        height=max(230, 34 * len(df) + 76),
        margin=dict(l=8, r=16, t=30, b=24),
        plot_bgcolor="white",
        xaxis=dict(
            range=[-1.05, 2.05],
            showticklabels=False,
            showgrid=False,
            zeroline=False,
            fixedrange=True,
        ),
        yaxis=dict(
            tickmode="array",
            tickvals=pos_y.tolist(),
            ticktext=df["etiqueta"].tolist(),
            range=[-0.6, len(df) + 0.45],
            automargin=True,
            fixedrange=True,
        ),
    )
    return fig


def _estilo_estado_detalle(estado: str) -> str:
    if estado in ("Fuera del rango", "Menor de 15 años"):
        return "color: #C0392B; font-weight: 600"
    if estado == "Truncada a 90":
        return "color: #E08A1E; font-weight: 600"
    if estado == "Sin dato":
        return "color: gray"
    return ""


def _render_seccion_explicabilidad(modelo, fila_x: pd.Series, prob_final: float) -> ExplicacionPaciente | None:
    st.markdown("#### Qué variables explican esta estimación")
    if modelo is None:
        st.info("No se recibió el modelo para calcular la explicabilidad individual.")
        return None

    explicador = _obtener_explicador(modelo)
    exp = explicar_paciente(modelo, fila_x, explicador=explicador)

    st.caption(
        f"Muestra cómo cada señal desplazó la estimación desde el riesgo base "
        f"({formato_porcentaje(exp.probabilidad_base_calibrada)}) hasta el valor final "
        f"({formato_porcentaje(prob_final)}). En rojo aparecen los factores que aumentan el riesgo y en verde los "
        "que lo reducen."
    )

    vista = st.segmented_control(
        "Agrupación",
        ("Por señal clínica", "Por variable individual"),
        default="Por señal clínica",
        help="«Por señal clínica» resume el peso conjunto de cada parámetro; «Por variable individual» muestra los "
             "indicadores específicos con mayor influencia.",
    )
    modo_grafico = "variables" if vista == "Por variable individual" else "grupos"
    st.plotly_chart(
        crear_grafico_shap(exp, modo=modo_grafico, max_barras=10),
        use_container_width=True,
        config={"displayModeBar": False},
    )

    col_up, col_down = st.columns(2)
    with col_up:
        with st.container(border=True):
            st.markdown("**Principales factores que aumentan el riesgo**")
            if exp.top_aumentan.empty:
                st.caption("Ninguna variable desplazó el riesgo hacia arriba en este paciente.")
            else:
                lineas_up = [
                    f"- **{r['etiqueta']}** (`{r['valor_texto']}`): {_formato_shap_texto(r['shap'])}"
                    for _, r in exp.top_aumentan.head(4).iterrows()
                ]
                st.markdown("\n".join(lineas_up))
    with col_down:
        with st.container(border=True):
            st.markdown("**Principales factores que reducen el riesgo**")
            if exp.top_reducen.empty:
                st.caption("Ninguna variable desplazó el riesgo hacia abajo en este paciente.")
            else:
                lineas_down = [
                    f"- **{r['etiqueta']}** (`{r['valor_texto']}`): {_formato_shap_texto(r['shap'])}"
                    for _, r in exp.top_reducen.head(4).iterrows()
                ]
                st.markdown("\n".join(lineas_down))

    with st.expander("Nota técnica sobre el cálculo de contribuciones", expanded=False):
        st.caption(
            "Las contribuciones SHAP se calculan exactamente sobre los árboles del clasificador antes de la "
            "calibración sigmoide de probabilidades. Como la curva de calibración es estrictamente creciente, "
            "el sentido de cada factor (aumenta o reduce el riesgo) se mantiene intacto en la probabilidad final."
        )
    return exp


def render_detalle(modelo=None) -> None:
    if modelo is None:
        modelo = obtener_modelo()

    encabezado_pagina(
        "Evaluación",
        "Detalle y explicabilidad",
        "Inspección individual del riesgo estimado, calidad de los registros, factores explicativos y rangos de referencia.",
    )

    pred = st.session_state.get("pred")
    if pred is None:
        with st.container(border=True):
            st.markdown("**No hay pacientes evaluados en esta sesión**")
            st.caption(
                "Para inspeccionar un paciente específico, primero evalúe uno o varios casos en el predictor "
                "o cargue los 12 casos simulados de ejemplo."
            )
            e1, e2 = st.columns(2)
            if e1.button("Ir al predictor", type="primary", use_container_width=True):
                ir_a("predictor")
            if e2.button("Cargar 12 casos de ejemplo", type="secondary", use_container_width=True):
                if cargar_lote_ejemplo(modelo):
                    st.rerun()
        return

    X = st.session_state["X"]
    meta = st.session_state.get("meta")

    opciones = construir_opciones_pacientes(pred)
    posiciones = [pos for pos, _ in opciones]
    etiquetas_por_pos = dict(opciones)

    id_guardado = st.session_state.get("detalle_paciente_id")
    idx_inicial = 0
    if id_guardado is not None:
        for i, pos_cand in enumerate(posiciones):
            if str(pred.index[pos_cand]) == str(id_guardado):
                idx_inicial = i
                break

    nav_izq, nav_der = st.columns([2.8, 1.0], vertical_alignment="bottom")
    etiqueta_sel = "Paciente (ordenado de mayor a menor probabilidad)" if len(pred) > 1 else "Paciente"
    pos = nav_izq.selectbox(
        etiqueta_sel,
        posiciones,
        index=idx_inicial,
        format_func=lambda i: etiquetas_por_pos[i],
    )
    id_actual = str(pred.index[pos])
    st.session_state["detalle_paciente_id"] = id_actual
    if nav_der.button("Volver al predictor", type="tertiary", use_container_width=True):
        ir_a("predictor")

    fila = pred.iloc[pos]
    fila_x = X.iloc[pos]
    fila_meta = meta.iloc[pos] if (meta is not None and len(meta) == len(pred)) else None
    p, nivel, alerta = float(fila["probabilidad"]), str(fila["nivel_riesgo"]), bool(fila["alerta"])

    ctx = resumen_contexto_paciente(fila_x, fila, fila_meta)

    with st.container(border=True):
        c1, c2 = st.columns([3, 2])
        with c1:
            st.plotly_chart(
                crear_grafico_riesgo(p, nivel, alerta),
                use_container_width=True,
                config={"displayModeBar": False},
            )
        with c2:
            st.metric("Probabilidad estimada", formato_porcentaje(p))
            b_izq, b_der = st.columns(2)
            with b_izq:
                badge_riesgo(nivel)
            with b_der:
                badge_alerta(alerta)
            st.caption(
                f"En la cohorte de evaluación falleció el {MORTALIDAD_POR_NIVEL[nivel]} "
                "de los pacientes clasificados en este nivel."
            )
        st.caption(ctx.zona_riesgo_texto)

    st.markdown("#### Cobertura y calidad de los datos")
    m1, m2, m3 = st.columns(3)
    with m1:
        with st.container(border=True):
            st.metric(
                "Registros en 48 h",
                str(ctx.n_registros) if ctx.n_registros is not None else "—",
                help="Cantidad de registros válidos en las primeras 48 horas.",
            )
    with m2:
        with st.container(border=True):
            st.metric(
                "Ventana cubierta",
                ctx.cobertura_horas,
                help="Hora mínima y máxima con registros válidos dentro de las primeras 48 horas en UCI.",
            )
    with m3:
        ayuda_vars = "Cantidad de variables clave de la tabla de referencia con al menos un valor calculado."
        if ctx.variables_medidas is not None:
            ayuda_vars += (
                f" Señales clínicas con al menos una medición válida: "
                f"{ctx.variables_medidas} de {ctx.total_variables_clinicas}."
            )
        with st.container(border=True):
            st.metric(
                "Variables clave con dato",
                f"{ctx.variables_detalle_disponibles} / {ctx.total_variables_detalle}",
                help=ayuda_vars,
            )

    warnings_pac = [a for a in ctx.avisos if a.nivel == "warning"]
    infos_pac = [a for a in ctx.avisos if a.nivel != "warning"]
    for aviso in warnings_pac:
        st.warning(aviso.texto)
    if len(infos_pac) == 1:
        st.info(infos_pac[0].texto)
    elif len(infos_pac) > 1:
        st.info("\n".join(f"- {a.texto}" for a in infos_pac))

    st.divider()
    exp = _render_seccion_explicabilidad(modelo, fila_x, p)

    st.divider()
    st.markdown("#### Comparación con rangos fisiológicos de referencia")
    st.caption(
        "Referencia clínica orientativa (independiente del modelo) para ubicar las mediciones del paciente "
        "frente a rangos habituales en UCI."
    )
    df_rangos = comparar_rangos_clinicos(fila_x)
    if not df_rangos.empty:
        st.plotly_chart(
            crear_grafico_rangos_clinicos(df_rangos),
            use_container_width=True,
            config={"displayModeBar": False},
        )
        if df_rangos["recortado"].any():
            st.caption(
                "Los rombos indican valores muy alejados del rango normal, acotados al borde para mantener "
                "legible la escala; revise la tabla o pase el cursor para ver el valor exacto."
            )

    detalle = tabla_variables_detalle(fila_x, ctx)
    # Tabla estática para que el texto se ajuste en pantallas angostas en lugar de cortarse
    st.table(
        detalle.style.hide(axis="index").map(_estilo_estado_detalle, subset=["Estado"])
    )

    df_csv_ind = csv_detalle_paciente(
        id_paciente=id_actual,
        fila_x=fila_x,
        fila_pred=fila,
        fila_meta=fila_meta,
        explicacion=exp,
        origen=str(st.session_state.get("origen", "")),
    )
    nombre_archivo = f"detalle_paciente_{sanitizar_nombre_archivo(id_actual)}.csv"
    with st.container(border=True):
        d_izq, d_der = st.columns([2.4, 1.3], vertical_alignment="center")
        with d_izq:
            st.markdown(f"**Exportar informe de «{id_actual}»**")
            st.caption("Incluye resumen del riesgo, calidad de los datos, contribuciones SHAP y tabla de referencia.")
        with d_der:
            st.download_button(
                "Descargar informe (CSV)",
                serializar_csv_excel(df_csv_ind),
                file_name=nombre_archivo,
                mime="text/csv",
                use_container_width=True,
            )


# Alias de compatibilidad
render_tab_detalle = render_detalle
