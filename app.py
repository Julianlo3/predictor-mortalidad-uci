"""Predictor de mortalidad en UCI — aplicación académica en Streamlit."""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.formulario import (CAMPOS, DEMOGRAFICOS, N_REGISTROS_TIPICO, SENALES, campos_de, validar_formulario,
                            variables_desde_formulario)
from src.modelo import CORTES_RIESGO, NIVELES, UMBRAL_ALERTA, cargar_modelo, columnas_del_modelo, predecir
from src.referencias import (AVISO, IMPORTANCIA, LIMITACIONES, METRICAS_PRUEBA, NIVELES_PRUEBA,
                             VARIABLES_DETALLE)
from src.series import COLUMNAS_SERIE, procesar_series
from src.validacion import validar

RAIZ = Path(__file__).resolve().parent
EJEMPLOS = RAIZ / "data" / "ejemplo_pacientes_sinteticos.csv"
PLANTILLA = RAIZ / "data" / "plantilla_entrada.csv"
EJEMPLO_SERIES = RAIZ / "data" / "ejemplo_series_sinteticas.csv"
PLANTILLA_SERIES = RAIZ / "data" / "plantilla_series_horarias.csv"
COLORES = {"Bajo": "#2E8B57", "Medio": "#E08A1E", "Alto": "#C0392B"}
AVISO_FORMULARIO = ("Con el formulario, la app no puede calcular las 70 medidas de complejidad ni el índice de shock "
                    "exacto, porque necesitan todas las mediciones. Comparado con el cálculo completo, en 1 de cada 10 "
                    "pacientes el nivel de riesgo cambia. Para un resultado exacto, cargue las series por hora.")
MODOS = ("Un paciente (formulario)", "Series por hora (formato del dataset)", "Varios pacientes (158 variables)")

st.set_page_config(page_title="Predictor de mortalidad en UCI", page_icon="🏥", layout="wide")


@st.cache_resource
def modelo():
    return cargar_modelo()


def porcentaje(p):
    return f"{100 * p:.1f} %".replace(".", ",")


def evaluar(df: pd.DataFrame, origen: str, avisos_previos=(), aproximado=False):
    """Valida las 158 variables (con columna id_paciente) y guarda la predicción en la sesión."""
    resultado = validar(df, columnas_del_modelo(modelo()))
    st.session_state["errores"] = resultado.errores
    st.session_state["avisos"] = list(avisos_previos) + resultado.avisos
    if resultado.valido:
        st.session_state["X"] = resultado.datos
        st.session_state["pred"] = predecir(modelo(), resultado.datos)
        st.session_state["origen"] = origen
        st.session_state["aproximado"] = aproximado
    else:
        for clave in ("X", "pred", "origen", "aproximado"):
            st.session_state.pop(clave, None)


def leer_csv(archivo, clave: str):
    """Lee un CSV subido solo una vez (Streamlit vuelve a ejecutar el script en cada interacción)."""
    if archivo is None or st.session_state.get(clave) == archivo.file_id:
        return None
    st.session_state[clave] = archivo.file_id
    try:
        return pd.read_csv(archivo)
    except Exception as e:  # CSV mal formado
        st.session_state["errores"] = [f"No se pudo leer el archivo como CSV: {e}"]
        st.session_state.pop("pred", None)
        return None


def evaluar_series(df: pd.DataFrame, origen: str):
    with st.spinner("Calculando las 158 variables a partir de las series…"):
        r = procesar_series(df, columnas_del_modelo(modelo()))
    if r.errores:
        st.session_state["errores"], st.session_state["avisos"] = r.errores, r.avisos
        for clave in ("X", "pred", "origen", "aproximado"):
            st.session_state.pop(clave, None)
    else:
        evaluar(r.variables.reset_index(), origen, r.avisos)


def llenar_formulario_de_ejemplo():
    """Carga en el formulario los valores de un paciente sintético de ejemplo (el SINT-03, de perfil crítico)."""
    fila = pd.read_csv(EJEMPLOS).set_index("id_paciente").loc["SINT-03"]
    st.session_state["f_id_paciente"] = "SINT-03 (ejemplo)"
    st.session_state["f_age"] = float(fila["age"])
    st.session_state["f_gender"] = 2 if fila["gender_2"] == 1 else 1
    st.session_state["f_weight"] = None if pd.isna(fila["weight"]) else float(fila["weight"])
    st.session_state["f_n_registros"] = int(round(np.expm1(fila["n_registros_log"])))
    for s in SENALES:
        for c in campos_de(s):
            if c == "primeras12_mean":
                v = fila[f"{s}_ult12_mean"] - fila[f"{s}_cambio"]
            elif c == "ultimo":
                v = fila["gcs_ultimo"]
            else:
                v = fila[f"{s}_{c}"]
            st.session_state[f"f_{s}_{c}"] = None if pd.isna(v) else round(float(v), 2)


def limpiar_formulario():
    for k in [k for k in st.session_state if k.startswith("f_")]:
        del st.session_state[k]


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
    st.subheader("1. Ingrese los datos")
    modo = st.radio("¿Cómo quiere ingresar los datos?", MODOS, horizontal=True,
                    help="El formulario sirve para un solo paciente. Las series por hora dan el resultado más exacto, "
                         "porque la app calcula todas las variables. El archivo de 158 variables sirve para muchos "
                         "pacientes ya procesados.")

    if modo == MODOS[0]:  # ------------------------------------------ Formulario
        st.markdown(
            "Escriba los valores de las **primeras 48 horas** del paciente. Pase el mouse sobre el ícono **?** de cada "
            "campo para ver qué significa. Solo la edad y el género son obligatorios: los campos vacíos se toman como "
            "**no medidos**, como pasa en una UCI.")
        st.info(AVISO_FORMULARIO, icon="ℹ️")
        b1, b2 = st.columns(2)
        b1.button("🧪 Llenar con un paciente de ejemplo", on_click=llenar_formulario_de_ejemplo,
                  use_container_width=True, help="Carga los valores del paciente sintético SINT-03 (perfil crítico).")
        b2.button("🧹 Limpiar formulario", on_click=limpiar_formulario, use_container_width=True)

        with st.form("formulario_paciente"):
            valores = {}
            st.markdown("**Datos del paciente**")
            c = st.columns(2) + st.columns(2)
            valores["id_paciente"] = c[0].text_input("Identificador (opcional)", key="f_id_paciente",
                                                     help="Un nombre o código para reconocer al paciente en los resultados.")
            valores["gender"] = c[1].selectbox(
                "Género", [1, 2], index=None, key="f_gender", placeholder="Seleccione",
                format_func=lambda g: f"{g}", help="Codificación del dataset original (1 o 2). En el proyecto se supuso "
                                                   "que 2 corresponde a mujer, pero el archivo no lo confirma.")
            for col, k in ((c[2], "age"), (c[3], "weight")):
                nombre, unidad, (lo, hi), desc = DEMOGRAFICOS[k]
                valores[k] = col.number_input(f"{nombre} ({unidad})", min_value=lo, max_value=hi, value=None,
                                              step=1.0, format="%.1f", key=f"f_{k}", help=desc)
            nombre, _, (lo, hi), desc = DEMOGRAFICOS["n_registros"]
            valores["n_registros"] = st.number_input(nombre, min_value=int(lo), max_value=int(hi),
                                                     value=N_REGISTROS_TIPICO, step=1, key="f_n_registros", help=desc)

            st.markdown("**Mediciones de las primeras 48 horas**")
            for s, (nombre, unidad, (lo, hi), desc, _) in SENALES.items():
                with st.expander(f"{nombre}" + (f" ({unidad})" if unidad else ""), expanded=(s == "gcs")):
                    st.caption(desc)
                    campos = campos_de(s)
                    paso = 0.01 if s == "ph" else (0.1 if s in ("temperature",) else 1.0)
                    for inicio in range(0, len(campos), 4):
                        cols = st.columns(4)
                        for col, campo in zip(cols, campos[inicio:inicio + 4]):
                            etiqueta, ayuda = CAMPOS[campo]
                            minimo, maximo = (0.0, hi - lo) if campo == "std" else (lo, hi)
                            valores[f"{s}_{campo}"] = col.number_input(
                                etiqueta, min_value=minimo, max_value=maximo, value=None, step=paso,
                                format="%.2f" if s == "ph" else "%.1f", key=f"f_{s}_{campo}",
                                help=f"{nombre}: {ayuda}")
            enviado = st.form_submit_button("Calcular riesgo", type="primary", use_container_width=True)

        if enviado:
            errores = validar_formulario(valores)
            if errores:
                st.session_state["errores"], st.session_state["avisos"] = errores, []
                for clave in ("X", "pred", "origen", "aproximado"):
                    st.session_state.pop(clave, None)
            else:
                X = variables_desde_formulario(valores, columnas_del_modelo(modelo()))
                evaluar(X.reset_index(), "formulario de un paciente", aproximado=True)

    elif modo == MODOS[1]:  # ---------------------------------------- Series por hora
        st.markdown(
            "Suba un CSV con **una fila por cada momento en que se registró algo**, como en el dataset original. La "
            "app calcula por su cuenta el promedio, el mínimo, el máximo, la desviación estándar, las últimas 12 horas, "
            "las medidas de complejidad y todo lo demás que el modelo necesita. Para varios pacientes, agregue la "
            "columna `id_paciente`.")
        with st.expander("Columnas del archivo"):
            st.table(pd.DataFrame({"Columna": ["id_paciente"] + list(COLUMNAS_SERIE),
                                   "Descripción": ["Identificador del paciente (opcional si hay uno solo)"]
                                   + list(COLUMNAS_SERIE.values())}).style.hide(axis="index"))
            st.caption("Obligatorias: hours, age y gender. Las celdas vacías significan que en ese momento no se midió "
                       "esa variable. Las filas después de la hora 48 se descartan.")
        archivo = st.file_uploader("CSV con series por hora", type=["csv"], label_visibility="collapsed",
                                   key="subida_series")
        b1, b2 = st.columns(2)
        b1.download_button("📄 Plantilla de series", PLANTILLA_SERIES.read_bytes(),
                           file_name="plantilla_series_horarias.csv", mime="text/csv", use_container_width=True,
                           help="Archivo vacío con las columnas del dataset original.")
        if b2.button("🧪 Series de ejemplo", use_container_width=True,
                     help="Las mediciones hora a hora de los 12 pacientes inventados (sintéticos)."):
            evaluar_series(pd.read_csv(EJEMPLO_SERIES), "series por hora de los pacientes sintéticos de ejemplo")
        datos = leer_csv(archivo, "id_series")
        if datos is not None:
            evaluar_series(datos, f"series por hora del archivo «{archivo.name}»")

    else:  # ------------------------------------------------------- 158 variables
        st.markdown(
            "Suba un archivo CSV con **una fila por paciente** y las **158 variables** del modelo, calculadas sobre "
            "las primeras 48 horas como en la Fase 3 del proyecto. Los valores deben ir **sin rellenar ni escalar**; "
            "las celdas vacías están permitidas, porque el modelo trabaja con datos faltantes. Puede incluir una "
            "columna `id_paciente`.")
        archivo = st.file_uploader("Archivo CSV", type=["csv"], label_visibility="collapsed", key="subida_158")
        col_b, col_c = st.columns(2)
        col_b.download_button("📄 Plantilla CSV", PLANTILLA.read_bytes(), file_name="plantilla_entrada.csv",
                              mime="text/csv", use_container_width=True,
                              help="Archivo vacío con los nombres exactos de las 158 columnas.")
        if col_c.button("🧪 Pacientes de ejemplo", use_container_width=True,
                        help="12 pacientes inventados (sintéticos); no son datos reales."):
            evaluar(pd.read_csv(EJEMPLOS), "pacientes sintéticos de ejemplo")
        datos = leer_csv(archivo, "id_158")
        if datos is not None:
            evaluar(datos, f"archivo «{archivo.name}»")

    for e in st.session_state.get("errores", []):
        st.error(e)
    for a in st.session_state.get("avisos", []):
        st.info(a)

    pred = st.session_state.get("pred")
    if pred is not None:
        st.subheader("2. Resultados")
        st.caption(f"Origen: {st.session_state['origen']}")
        if st.session_state.get("aproximado"):
            st.caption("Resultado aproximado: las medidas de complejidad no se pudieron calcular con el formulario.")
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
        st.caption("Ingrese los datos o use los ejemplos para probar la aplicación.")

# ---------------------------------------------------------------- Detalle
with tab_detalle:
    pred = st.session_state.get("pred")
    if pred is None:
        st.info("Primero ingrese los datos o use los ejemplos en la pestaña «Evaluar pacientes».")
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
        if st.session_state.get("aproximado"):
            st.caption("Con el formulario, el índice de shock se aproxima con la frecuencia cardiaca y la presión "
                       "sistólica que se escribieron.")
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
