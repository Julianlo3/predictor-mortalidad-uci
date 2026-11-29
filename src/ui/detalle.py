"""Pestaña «Detalle de un paciente»: riesgo, contexto individual, explicabilidad SHAP (A) y rangos UCI (B)."""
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
from src.ui.comunes import COLORES

COLOR_AUMENTA = "#C0392B"
COLOR_REDUCE = "#2E8B57"
COLOR_NEUTRO = "#64748B"


@st.cache_resource
def _obtener_explicador(_modelo):
    return crear_explicador(_modelo)


def _formato_shap_texto(valor: float) -> str:
    signo = "+" if valor > 0 else ("−" if valor < 0 else "")
    return f"{signo}{formato_numero_es(abs(valor), 2)}"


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


def _acortar_etiqueta(texto: str, max_len: int = 38) -> str:
    return texto if len(texto) <= max_len else texto[: max_len - 1].rstrip() + "…"


def crear_grafico_shap(
    explicacion: ExplicacionPaciente,
    modo: str = "grupos",
    max_barras: int = 10,
) -> go.Figure:
    """Gráfico Plotly de barras divergentes SHAP (Parte A): agrupado por señal clínica o top variables exactas."""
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
                f"Aporte SHAP: {_formato_shap_texto(r['shap'])} log-odds ({r['direccion']})"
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
                f"<b>{r['grupo']}</b> ({int(r['n_variables'])} var.)<br>"
                f"Aporte SHAP acumulado: {_formato_shap_texto(r['shap'])} log-odds ({r['direccion']})<br>"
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
        textfont=dict(size=11, color="#1B263B"),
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
            title="← Reduce riesgo  |  Aporte SHAP (log-odds)  |  Aumenta riesgo →",
            zeroline=False,
            gridcolor="#F1F5F9",
            fixedrange=True,
        ),
        yaxis=dict(
            automargin=True,
            fixedrange=True,
        ),
        showlegend=False,
    )
    return fig


def crear_grafico_rangos_clinicos(df_rangos: pd.DataFrame) -> go.Figure:
    """Gráfico Plotly (Parte B): posición normalizada de cada variable medida frente al rango fisiológico UCI."""
    df = df_rangos.iloc[::-1].reset_index(drop=True)
    fig = go.Figure()

    # Franja verde del rango fisiológico normal [0, 1]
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
        textfont=dict(size=11, color="#1B263B"),
        marker=dict(size=12, color=colores, symbol=simbolos, line=dict(color="white", width=1.8)),
        customdata=hovers,
        hovertemplate="%{customdata}<extra></extra>",
        showlegend=False,
    ))

    # Encabezados de zona encima de las filas (compactos para pantallas angostas)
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
    if estado in ("Fuera del rango", "Fuera de dominio (< 15)"):
        return "color: #C0392B; font-weight: 600"
    if estado == "Truncada a 90":
        return "color: #E08A1E; font-weight: 600"
    if estado == "Sin dato":
        return "color: gray"
    return ""


def _render_seccion_explicabilidad(modelo, fila_x: pd.Series, prob_final: float) -> ExplicacionPaciente | None:
    st.markdown("#### Por qué el modelo estimó este riesgo (explicabilidad individual)")
    if modelo is None:
        st.info("No se recibió el modelo para calcular la explicabilidad local.")
        return None

    explicador = _obtener_explicador(modelo)
    exp = explicar_paciente(modelo, fila_x, explicador=explicador)

    st.caption(
        f"Contribución exacta de las variables dentro de los 185 árboles del modelo para mover a este paciente "
        f"desde la referencia base ({formato_porcentaje(exp.probabilidad_base_calibrada)}) hasta su probabilidad "
        f"estimada ({formato_porcentaje(prob_final)}). Las barras en rojo aumentan el riesgo y en verde lo reducen."
    )

    vista = st.radio(
        "Nivel de detalle de la explicación",
        ("Por señal clínica (agrupada)", "Top variables exactas del modelo"),
        horizontal=True,
        key="detalle_vista_shap",
        help="La vista agrupada suma los aportes SHAP de todas las métricas derivadas de cada señal clínica; "
             "la vista exacta muestra las variables internas individuales con mayor peso en este paciente.",
    )
    modo_grafico = "grupos" if vista.startswith("Por señal") else "variables"
    st.plotly_chart(
        crear_grafico_shap(exp, modo=modo_grafico, max_barras=10),
        use_container_width=True,
        config={"displayModeBar": False},
    )

    col_up, col_down = st.columns(2)
    with col_up:
        st.markdown("**Principales factores que aumentan el riesgo**")
        if exp.top_aumentan.empty:
            st.caption("Ninguna variable empujó el riesgo hacia arriba en este paciente.")
        else:
            lineas_up = [
                f"- **{r['etiqueta']}** (`{r['valor_texto']}`): {_formato_shap_texto(r['shap'])}"
                for _, r in exp.top_aumentan.head(4).iterrows()
            ]
            st.markdown("\n".join(lineas_up))
    with col_down:
        st.markdown("**Principales factores que reducen el riesgo**")
        if exp.top_reducen.empty:
            st.caption("Ninguna variable redujo el riesgo en este paciente.")
        else:
            lineas_down = [
                f"- **{r['etiqueta']}** (`{r['valor_texto']}`): {_formato_shap_texto(r['shap'])}"
                for _, r in exp.top_reducen.head(4).iterrows()
            ]
            st.markdown("\n".join(lineas_down))

    st.caption(
        "Nota técnica: los valores SHAP se calculan con `TreeExplainer` en la escala interna del modelo "
        "(`log-odds`) antes de la calibración sigmoide. Como la curva sigmoide calibrada es estrictamente creciente, "
        "la dirección de cada factor (aumenta o reduce el riesgo) se conserva exactamente en la probabilidad final."
    )
    return exp


def render_tab_detalle(modelo=None) -> None:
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
        ayuda_vars += (
            f" Señales clínicas originales medidas tras limpieza: "
            f"{ctx.variables_medidas} de {ctx.total_variables_clinicas}."
        )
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

    st.divider()
    exp = _render_seccion_explicabilidad(modelo, fila_x, p)

    st.divider()
    st.markdown("#### Contexto clínico frente a rangos fisiológicos UCI")
    st.caption(
        "Referencia clínica complementaria (externa al modelo): muestra qué tan cerca o lejos están las mediciones "
        "calculadas del paciente frente a rangos fisiológicos normales generales de UCI."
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
                "Los marcadores en forma de rombo indican valores muy alejados del rango normal (recortados "
                "visualmente en el borde del gráfico; pase el cursor o revise la tabla para ver el valor exacto)."
            )

    detalle = tabla_variables_detalle(fila_x, ctx)
    # Tabla estática: el texto se ajusta en varias líneas en pantallas angostas en lugar de cortarse
    st.table(
        detalle.style.hide(axis="index").map(_estilo_estado_detalle, subset=["Estado"])
    )

    id_actual = str(pred.index[pos])
    df_csv_ind = csv_detalle_paciente(
        id_paciente=id_actual,
        fila_x=fila_x,
        fila_pred=fila,
        fila_meta=fila_meta,
        explicacion=exp,
        origen=str(st.session_state.get("origen", "")),
    )
    nombre_archivo = f"detalle_paciente_{sanitizar_nombre_archivo(id_actual)}.csv"
    st.download_button(
        "Descargar informe individual del paciente (CSV)",
        serializar_csv_excel(df_csv_ind),
        file_name=nombre_archivo,
        mime="text/csv",
        help="Descarga en formato CSV el resumen del paciente, contexto de registros, aportes SHAP y referencia UCI.",
    )
