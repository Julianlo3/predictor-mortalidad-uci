"""Predictor de mortalidad en UCI — aplicación académica en Streamlit."""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.modelo import CORTES_RIESGO, NIVELES, UMBRAL_ALERTA, cargar_modelo, columnas_del_modelo, predecir
from src.referencias import (AVISO, IMPORTANCIA, LIMITACIONES, METRICAS_PRUEBA, NIVELES_PRUEBA,
                             VARIABLES_DETALLE)
from src.validacion import validar

RAIZ = Path(__file__).resolve().parent
EJEMPLOS = RAIZ / "data" / "ejemplo_pacientes_sinteticos.csv"
PLANTILLA = RAIZ / "data" / "plantilla_entrada.csv"
COLORES = {"Bajo": "#2E8B57", "Medio": "#E08A1E", "Alto": "#C0392B"}

st.set_page_config(page_title="Predictor de mortalidad en UCI", page_icon="🏥", layout="wide")


@st.cache_resource
def modelo():
    return cargar_modelo()


def porcentaje(p):
    return f"{100 * p:.1f} %".replace(".", ",")


def evaluar(df: pd.DataFrame, origen: str):
    resultado = validar(df, columnas_del_modelo(modelo()))
    st.session_state["errores"] = resultado.errores
    st.session_state["avisos"] = resultado.avisos
    if resultado.valido:
        st.session_state["X"] = resultado.datos
        st.session_state["pred"] = predecir(modelo(), resultado.datos)
        st.session_state["origen"] = origen
    else:
        for clave in ("X", "pred", "origen"):
            st.session_state.pop(clave, None)


# ---------------------------------------------------------------- Encabezado
st.title("Predictor de mortalidad en UCI")
st.caption("Probabilidad de fallecer durante la hospitalización a partir de las primeras 48 horas en la Unidad de "
           "Cuidados Intensivos, con clasificación en riesgo bajo, medio o alto.")
st.warning(AVISO, icon="⚠️")

with st.sidebar:
    st.header("Cómo se clasifica")
    st.markdown(
        f"- **Riesgo bajo:** probabilidad menor a {porcentaje(CORTES_RIESGO[0])}\n"
        f"- **Riesgo medio:** de {porcentaje(CORTES_RIESGO[0])} a {porcentaje(CORTES_RIESGO[1])}\n"
        f"- **Riesgo alto:** {porcentaje(CORTES_RIESGO[1])} o más\n"
        f"- **Alerta:** probabilidad de {porcentaje(UMBRAL_ALERTA)} o más")
    st.caption("Umbrales fijados con el grupo de validación en la Fase 4 del proyecto. La mortalidad general de los "
               "datos de entrenamiento es 13,2 %. La alerta empieza dentro del riesgo medio: un paciente de riesgo "
               "medio con probabilidad menor a 14,2 % no recibe alerta.")
    st.divider()
    st.markdown("**Modelo:** HistGradientBoosting calibrado (método sigmoide), 158 variables. "
                "Datos: MIMIC-III, 21.139 estancias.")

tab_evaluar, tab_detalle, tab_modelo = st.tabs(["Evaluar pacientes", "Detalle de un paciente", "Sobre el modelo"])

# ---------------------------------------------------------------- Evaluar
with tab_evaluar:
    st.subheader("1. Cargue los datos")
    st.markdown(
        "Suba un archivo CSV con **una fila por paciente** y las **158 variables** del modelo, calculadas sobre las "
        "primeras 48 horas como en la Fase 3 del proyecto. Los valores deben ir **sin rellenar ni escalar**; las "
        "celdas vacías están permitidas, porque el modelo trabaja con datos faltantes. Puede incluir una columna "
        "`id_paciente`.")
    archivo = st.file_uploader("Archivo CSV", type=["csv"], label_visibility="collapsed")
    col_b, col_c = st.columns(2)
    with col_b:
        st.download_button("📄 Plantilla CSV", PLANTILLA.read_bytes(), file_name="plantilla_entrada.csv",
                           mime="text/csv", use_container_width=True,
                           help="Archivo vacío con los nombres exactos de las 158 columnas.")
    with col_c:
        usar_ejemplos = st.button("🧪 Pacientes de ejemplo", use_container_width=True,
                                  help="12 pacientes inventados (sintéticos); no son datos reales.")

    if archivo is not None and st.session_state.get("archivo_id") != archivo.file_id:
        st.session_state["archivo_id"] = archivo.file_id
        try:
            evaluar(pd.read_csv(archivo), f"archivo «{archivo.name}»")
        except Exception as e:  # CSV mal formado
            st.session_state["errores"] = [f"No se pudo leer el archivo como CSV: {e}"]
            st.session_state.pop("pred", None)
    if usar_ejemplos:
        st.session_state.pop("archivo_id", None)
        evaluar(pd.read_csv(EJEMPLOS), "pacientes sintéticos de ejemplo")

    for e in st.session_state.get("errores", []):
        st.error(e)
    for a in st.session_state.get("avisos", []):
        st.info(a)

    pred = st.session_state.get("pred")
    if pred is not None:
        st.subheader("2. Resultados")
        st.caption(f"Origen: {st.session_state['origen']}")
        conteo = pred["nivel_riesgo"].value_counts()
        m = st.columns(4)
        m[0].metric("Pacientes evaluados", len(pred))
        for i, nivel in enumerate(NIVELES, start=1):
            m[i].metric(f"Riesgo {nivel.lower()}", int(conteo.get(nivel, 0)))
        st.markdown(f"**Pacientes con alerta:** {int(pred['alerta'].sum())} de {len(pred)}")

        tabla = pd.DataFrame({
            "Probabilidad": pred["probabilidad"],
            "Nivel de riesgo": pred["nivel_riesgo"],
            "Alerta": np.where(pred["alerta"], "Sí", "No"),
        }, index=pred.index).sort_values("Probabilidad", ascending=False)
        st.dataframe(
            tabla.style.format({"Probabilidad": "{:.1%}"})
                 .map(lambda v: f"color: {COLORES.get(v, 'inherit')}; font-weight: 600", subset=["Nivel de riesgo"]),
            use_container_width=True)

        salida = tabla.reset_index().rename(columns={"index": "id_paciente"})
        salida["Probabilidad"] = salida["Probabilidad"].round(4)
        st.download_button("Descargar resultados (CSV)", salida.to_csv(index=False).encode("utf-8"),
                           file_name="resultados_riesgo.csv", mime="text/csv")
        st.caption("Para ver los valores de un paciente, abra la pestaña «Detalle de un paciente».")
    else:
        st.caption("Suba su archivo o pulse «Pacientes de ejemplo» para probar la aplicación.")

# ---------------------------------------------------------------- Detalle
with tab_detalle:
    pred = st.session_state.get("pred")
    if pred is None:
        st.info("Primero cargue un archivo o use los pacientes de ejemplo en la pestaña «Evaluar pacientes».")
    else:
        X = st.session_state["X"]
        paciente = st.selectbox("Paciente", pred.index.tolist())
        fila = pred.loc[paciente]
        p, nivel = float(fila["probabilidad"]), fila["nivel_riesgo"]

        c1, c2 = st.columns([3, 2])
        with c1:
            fig = go.Figure()
            for (ini, fin), n in zip([(0, CORTES_RIESGO[0]), CORTES_RIESGO, (CORTES_RIESGO[1], 1)], NIVELES):
                fig.add_shape(type="rect", x0=100 * ini, x1=100 * fin, y0=0, y1=1, fillcolor=COLORES[n],
                              opacity=0.18, line_width=0)
                fig.add_annotation(x=100 * (ini + fin) / 2 if n != "Alto" else 65, y=1.15, text=n,
                                   showarrow=False, font=dict(color=COLORES[n], size=12))
            fig.add_vline(x=100 * UMBRAL_ALERTA, line_dash="dot", line_color="gray",
                          annotation_text="umbral de alerta", annotation_position="bottom right")
            fig.add_trace(go.Scatter(x=[100 * p], y=[0.5], mode="markers+text", text=[porcentaje(p)],
                                     textposition="top center", marker=dict(size=18, color=COLORES[nivel]),
                                     showlegend=False))
            fig.update_layout(height=190, margin=dict(l=10, r=10, t=30, b=30), yaxis=dict(visible=False, range=[0, 1.3]),
                              xaxis=dict(range=[0, 100], ticksuffix=" %", title="Probabilidad de fallecer"),
                              plot_bgcolor="white")
            st.plotly_chart(fig, use_container_width=True)
        with c2:
            st.metric("Probabilidad estimada", porcentaje(p))
            st.markdown(f"**Nivel de riesgo:** <span style='color:{COLORES[nivel]};font-weight:700'>{nivel}</span>",
                        unsafe_allow_html=True)
            st.markdown(f"**Alerta:** {'Sí' if fila['alerta'] else 'No'}")
            mortalidad = {"Bajo": "3,8 %", "Medio": "18,5 %", "Alto": "51,1 %"}[nivel]
            st.caption(f"En el grupo de prueba del proyecto falleció el {mortalidad} de los pacientes de este nivel.")

        st.markdown("#### Valores del paciente en las variables más importantes del modelo")
        st.caption("Estas son las variables que más pesan en el modelo en general (importancia por permutación). "
                   "La tabla muestra los valores de este paciente al lado de un rango de referencia clínico general. "
                   "**No explica por qué el modelo dio esta probabilidad**: el modelo combina las 158 variables.")
        filas = []
        for var, (desc, rango, unidad) in VARIABLES_DETALLE.items():
            v = X.loc[paciente, var]
            if pd.isna(v):
                estado, valor = "Sin dato", "—"
            else:
                decimales = 2 if var in ("shock_index_ult12_max", "ph_min") else (0 if var == "gcs_ultimo" else 1)
                valor = f"{v:.{decimales}f}".replace(".", ",") + (f" {unidad}" if unidad else "")
                estado = "—" if rango is None else ("Dentro del rango" if rango[0] <= v <= rango[1] else "Fuera del rango")
            filas.append({"Variable": desc, "Valor": valor,
                          "Rango de referencia": "—" if rango is None
                          else f"{rango[0]} – {rango[1]} {unidad}".strip().replace(".", ","),
                          "Estado": estado})
        detalle = pd.DataFrame(filas).rename(columns={"Rango de referencia": "Referencia"})
        # Tabla estática: el texto se ajusta en varias líneas en pantallas angostas en lugar de cortarse
        st.table(detalle.style.hide(axis="index")
                 .map(lambda s: "color: #C0392B; font-weight: 600" if s == "Fuera del rango"
                      else ("color: gray" if s == "Sin dato" else ""), subset=["Estado"]))
        if pd.isna(X.loc[paciente, "gcs_ultimo"]):
            st.warning("Este paciente no tiene escala de Glasgow registrada. En el proyecto, el modelo fue mucho menos "
                       "preciso en estos casos (AUPRC de 0,329 frente a 0,596 con Glasgow).")

# ---------------------------------------------------------------- Sobre el modelo
with tab_modelo:
    st.subheader("Qué hace el modelo")
    st.markdown(
        "Con los datos de las primeras 48 horas de una estancia en UCI (signos vitales, glucosa, pH, escala de Glasgow, "
        "edad, género y peso), el modelo estima la probabilidad de que el paciente fallezca durante la hospitalización. "
        "Las mediciones de cada paciente se resumen en 158 variables: promedios, mínimos, máximos y variación; cómo "
        "estaba en las últimas 12 horas y cuánto cambió; medidas de complejidad de cada señal, e indicadores de qué "
        "exámenes faltan. Se eligió HistGradientBoosting entre seis técnicas, siguiendo la metodología CRISP-DM.")

    st.subheader("Desempeño en el grupo de prueba (3.171 estancias, 419 fallecidos)")
    st.dataframe(pd.DataFrame(METRICAS_PRUEBA, columns=["Métrica", "Valor", "Qué significa"]),
                 use_container_width=True, hide_index=True)
    st.dataframe(pd.DataFrame(NIVELES_PRUEBA, columns=["Nivel", "Pacientes de cada 100", "Mortalidad del nivel",
                                                       "Parte de todos los fallecidos"]),
                 use_container_width=True, hide_index=True)
    st.caption("El 11 % de los pacientes que el modelo pone en riesgo alto reúne el 44 % de los fallecidos.")

    st.subheader("Variables más influyentes")
    imp = pd.DataFrame(IMPORTANCIA, columns=["variable", "importancia"]).iloc[::-1]
    fig = go.Figure(go.Bar(x=imp["importancia"], y=imp["variable"], orientation="h", marker_color="#0F6CBD"))
    fig.update_layout(height=450, margin=dict(l=10, r=10, t=10, b=40), plot_bgcolor="white",
                      xaxis_title="Cuánto empeora el AUPRC si se desordena la variable")
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Limitaciones")
    st.markdown("\n".join(f"- {t}" for t in LIMITACIONES))
