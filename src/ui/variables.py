"""Página «Variables y formatos»: diagrama del flujo, diccionario CSV, reglas y composición de 158 variables."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.caracteristicas import LIMITES, MIN_PUNTOS
from src.detalle import formato_numero_es
from src.formulario import ESPECIFICACION_TABLA, MIN_REGISTROS_FORMULARIO
from src.referencias import GRUPOS_158_VARIABLES
from src.series import (
    COLUMNAS_DATASET_IGNORADAS,
    COLUMNAS_SERIE,
    EDAD_MAX_ENTRENAMIENTO,
    MEDICIONES,
    ORDEN_PLANTILLA,
)
from src.ui.comunes import EJEMPLO_SERIES, PLANTILLA_SERIES, ir_a
from src.ui.estilos import encabezado_pagina, tarjeta_reglas
from src.ui.graficos_svg import svg_flujo_pipeline

_DESC_EXTRA = {
    "icustay": ("Identificador de estancia", "Identificador único del paciente o estancia en UCI (también se acepta id_paciente o id)."),
    "height": ("Estatura", "Estatura en cm. Se admite en el archivo por compatibilidad con MIMIC-III, pero se omite al calcular el riesgo."),
    "day": ("Día de registro", "Día 1 o 2 desde el ingreso. Se admite por compatibilidad con MIMIC-III, pero se omite al calcular el riesgo."),
    "mortality": ("Desenlace real", "Variable objetivo 0/1 en datos históricos. Se admite por compatibilidad, pero se omite al predecir."),
}


def _formato_limite(col: str) -> str:
    if col == "hours":
        return "0 – 48 h"
    if col == "age":
        return f"> 0 años (se ajusta a {int(EDAD_MAX_ENTRENAMIENTO)} si es mayor)"
    if col == "gender":
        return "1 o 2"
    if col not in LIMITES:
        return "—"
    lo, hi = LIMITES[col]
    dec = 1 if isinstance(lo, float) or isinstance(hi, float) else 0
    return f"{formato_numero_es(lo, dec)} – {formato_numero_es(hi, dec)}"


def construir_tabla_variables_csv() -> pd.DataFrame:
    """Genera la tabla completa de las 18 columnas compatibles con el formato CSV de MIMIC-III."""
    espec_por_col = {c.columna_dataset: c for c in ESPECIFICACION_TABLA}
    filas = []
    for col in ORDEN_PLANTILLA:
        if col in ("hours", "age", "gender"):
            categoria = "Obligatoria"
            obligatoria = "Sí"
        elif col in MEDICIONES:
            categoria = "Medición clínica"
            obligatoria = "No"
        elif col in COLUMNAS_DATASET_IGNORADAS:
            categoria = "Omitida al predecir"
            obligatoria = "No"
        else:
            categoria = "Opcional"
            obligatoria = "No"

        if col in espec_por_col:
            espec = espec_por_col[col]
            nombre = espec.etiqueta
            descripcion = espec.descripcion
            ref_normal = espec.rango_normal
        elif col in _DESC_EXTRA:
            nombre, descripcion = _DESC_EXTRA[col]
            ref_normal = "—"
        else:
            nombre = {"age": "Edad", "gender": "Género", "weight": "Peso (kg)"}.get(col, col)
            descripcion = COLUMNAS_SERIE.get(col, "")
            ref_normal = "—"

        filas.append({
            "Columna CSV": col,
            "Variable": nombre,
            "Categoría": categoria,
            "Rango válido": _formato_limite(col),
            "Referencia habitual": ref_normal,
            "Obligatoria": obligatoria,
            "Descripción": descripcion,
        })
    return pd.DataFrame(filas)


def crear_grafico_grupos_158() -> go.Figure:
    """Gráfico horizontal de la composición de las 158 características derivadas."""
    df = pd.DataFrame(GRUPOS_158_VARIABLES, columns=["Grupo", "Cantidad", "Detalle"])
    df = df.sort_values("Cantidad", ascending=True).reset_index(drop=True)
    total = int(df["Cantidad"].sum())
    textos = [f"{int(c)} ({100 * c / total:.0f} %)" for c in df["Cantidad"]]
    colores = ["#94A3B8", "#64748B", "#4F83B8", "#2B74B9", "#0F6CBD", "#0A3666"][: len(df)]

    fig = go.Figure(go.Bar(
        x=df["Cantidad"],
        y=df["Grupo"],
        orientation="h",
        marker_color=colores,
        text=textos,
        textposition="outside",
        textfont=dict(size=11, color="#182433"),
        customdata=df["Detalle"],
        hovertemplate="<b>%{y}</b><br>Variables: %{x}<br>%{customdata}<extra></extra>",
        cliponaxis=False,
    ))
    fig.update_layout(
        height=275,
        margin=dict(l=8, r=58, t=8, b=36),
        plot_bgcolor="white",
        xaxis=dict(
            range=[0, max(df["Cantidad"]) * 1.26],
            title="Cantidad de características",
            gridcolor="#F1F5F9",
            fixedrange=True,
        ),
        yaxis=dict(automargin=True, fixedrange=True),
        showlegend=False,
    )
    return fig


def render_variables() -> None:
    encabezado_pagina(
        "Referencia de datos",
        "Variables y formatos de entrada",
        "Usted solo ingresa mediciones clínicas por hora y datos demográficos básicos. "
        "La aplicación deriva automáticamente las 158 características que utiliza el modelo.",
    )

    st.html(svg_flujo_pipeline())

    b1, b2, b3 = st.columns(3)
    b1.download_button(
        "Descargar plantilla CSV (18 columnas)",
        PLANTILLA_SERIES.read_bytes(),
        file_name="plantilla_series_horarias.csv",
        mime="text/csv",
        icon=":material/download:",
        use_container_width=True,
        help="Archivo CSV vacío con las 18 columnas compatibles con MIMIC-III.",
    )
    b2.download_button(
        "Descargar casos de ejemplo (CSV)",
        EJEMPLO_SERIES.read_bytes(),
        file_name="ejemplo_series_sinteticas.csv",
        mime="text/csv",
        icon=":material/dataset:",
        use_container_width=True,
        help="12 pacientes simulados (no corresponden a pacientes reales) para probar la carga por archivo.",
    )
    if b3.button("Ir al predictor", type="primary", icon=":material/arrow_forward:", use_container_width=True):
        ir_a("predictor")

    st.markdown("### :material/table_chart: Columnas admitidas en archivo CSV y formulario")
    tabla_completa = construir_tabla_variables_csv()
    filtro = st.segmented_control(
        "Filtrar columnas",
        ("Todas (18)", "Obligatorias (3)", "Mediciones clínicas (10)", "Opcionales u omitidas (5)"),
        default="Todas (18)",
        label_visibility="collapsed",
    )
    if filtro == "Obligatorias (3)":
        vista = tabla_completa[tabla_completa["Categoría"] == "Obligatoria"]
    elif filtro == "Mediciones clínicas (10)":
        vista = tabla_completa[tabla_completa["Categoría"] == "Medición clínica"]
    elif filtro == "Opcionales u omitidas (5)":
        vista = tabla_completa[tabla_completa["Categoría"].isin(["Opcional", "Omitida al predecir"])]
    else:
        vista = tabla_completa

    st.dataframe(
        vista[["Columna CSV", "Variable", "Categoría", "Rango válido", "Referencia habitual", "Obligatoria", "Descripción"]],
        use_container_width=True,
        hide_index=True,
    )

    st.markdown("### :material/verified_user: Reglas de validación y limpieza automática")
    r1, r2 = st.columns(2)
    with r1:
        tarjeta_reglas(
            "Datos admitidos y compatibilidad",
            [
                ("Celdas vacías permitidas", "deje en blanco cualquier medición no tomada en una hora."),
                ("Identificador de estancia", "use icustay (también se aceptan id_paciente o id). Si se omite en un CSV, todas las filas se agrupan como un solo paciente."),
                ("Anonimización de edad", f"las edades mayores a {int(EDAD_MAX_ENTRENAMIENTO)} años se ajustan a {int(EDAD_MAX_ENTRENAMIENTO)} por consistencia con MIMIC-III."),
                ("Columnas omitidas", "height, day y mortality se aceptan por compatibilidad y se excluyen antes de estimar el riesgo."),
            ],
            acento="#0F6CBD",
            fondo="#EEF5FC",
        )
    with r2:
        tarjeta_reglas(
            "Controles fisiológicos y de ventana temporal",
            [
                ("Ventana estricta de 48 horas", "los registros fuera del intervalo de 0 a 48 horas se descartan con aviso."),
                ("Coherencia de presión arterial", "si en una fila la presión sistólica es menor que la diastólica, ambas quedan sin dato."),
                ("Límites fisiológicos", "los valores fuera del rango válido de la tabla superior se descartan como no medidos."),
                ("Mínimos de registro", f"el formulario exige al menos {MIN_REGISTROS_FORMULARIO} horas distintas; las medidas de complejidad temporal requieren al menos {MIN_PUNTOS} registros."),
            ],
            acento="#E08A1E",
            fondo="#FEF6EB",
        )

    st.markdown("### :material/hub: Composición de las 158 características del modelo")
    st.caption(
        "A partir de las filas horarias válidas de cada paciente, la aplicación construye seis grupos de variables "
        "sin imputar ni escalar los datos faltantes."
    )
    g1, g2 = st.columns([1.05, 1.15], vertical_alignment="center")
    with g1:
        st.plotly_chart(crear_grafico_grupos_158(), use_container_width=True, config={"displayModeBar": False})
    with g2:
        df_grupos = pd.DataFrame(GRUPOS_158_VARIABLES, columns=["Grupo", "Cantidad", "Qué incluye"])
        st.table(df_grupos.style.hide(axis="index"))
