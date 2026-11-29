"""Constantes visuales, carga cacheada del modelo, navegación y estado persistente de sesión."""
from pathlib import Path

import pandas as pd
import streamlit as st

from src.detalle import construir_opciones_pacientes, formato_porcentaje as porcentaje
from src.formulario import tabla_inicial_vacia
from src.modelo import NIVELES, cargar_modelo, columnas_del_modelo, predecir
from src.series import procesar_series

RAIZ = Path(__file__).resolve().parents[2]
EJEMPLO_SERIES = RAIZ / "data" / "ejemplo_series_sinteticas.csv"
PLANTILLA_SERIES = RAIZ / "data" / "plantilla_series_horarias.csv"
COLORES = {"Bajo": "#2E8B57", "Medio": "#E08A1E", "Alto": "#C0392B"}


@st.cache_resource
def obtener_modelo():
    return cargar_modelo()


def borrador_vacio() -> dict:
    return {
        "id_paciente": "",
        "age": None,
        "gender": None,
        "weight": None,
        "tabla": tabla_inicial_vacia(),
    }


def asegurar_estado_sesion() -> None:
    """Inicializa claves independientes de widgets para conservar datos al navegar entre páginas."""
    if "pred_modo" not in st.session_state:
        st.session_state["pred_modo"] = "Ingreso manual"
    if "f_pacientes" not in st.session_state:
        st.session_state["f_pacientes"] = {}
    if "f_editando" not in st.session_state:
        st.session_state["f_editando"] = None
    if "f_borrador" not in st.session_state:
        st.session_state["f_borrador"] = borrador_vacio()
    if "f_tabla_version" not in st.session_state:
        st.session_state["f_tabla_version"] = 0
    if "res_filtros" not in st.session_state:
        st.session_state["res_filtros"] = {"niveles": list(NIVELES), "solo_alerta": False}
    if "detalle_paciente_id" not in st.session_state:
        st.session_state["detalle_paciente_id"] = None
    if "lote_version" not in st.session_state:
        st.session_state["lote_version"] = 0


def registrar_paginas(paginas: dict) -> None:
    st.session_state["_paginas"] = paginas


def ir_a(clave_pagina: str) -> None:
    paginas = st.session_state.get("_paginas", {})
    if clave_pagina in paginas:
        st.switch_page(paginas[clave_pagina])


def abrir_detalle_paciente(id_paciente: str) -> None:
    st.session_state["detalle_paciente_id"] = str(id_paciente)
    ir_a("detalle")


def limpiar_resultado() -> None:
    for clave in (
        "X",
        "meta",
        "pred",
        "origen",
        "detalle_paciente_id",
        "errores",
        "avisos",
        "res_filtro_niveles",
        "res_solo_alerta",
    ):
        st.session_state.pop(clave, None)
    st.session_state["res_filtros"] = {"niveles": list(NIVELES), "solo_alerta": False}


def evaluar_series_y_guardar(modelo, df: pd.DataFrame, origen: str) -> bool:
    """Procesa las series horarias, ejecuta la predicción y actualiza la sesión."""
    with st.spinner("Procesando mediciones y estimando el riesgo…"):
        r = procesar_series(df, columnas_del_modelo(modelo))
    st.session_state["errores"] = r.errores
    st.session_state["avisos"] = r.avisos
    st.session_state["res_filtros"] = {"niveles": list(NIVELES), "solo_alerta": False}
    st.session_state.pop("res_filtro_niveles", None)
    st.session_state.pop("res_solo_alerta", None)
    if r.valido:
        pred = predecir(modelo, r.variables)
        st.session_state["X"] = r.variables
        st.session_state["meta"] = r.metadatos
        st.session_state["pred"] = pred
        st.session_state["origen"] = origen
        # El selector de pacientes usa este número en su clave para no conservar la selección del lote anterior
        st.session_state["lote_version"] = st.session_state.get("lote_version", 0) + 1
        opciones = construir_opciones_pacientes(pred)
        st.session_state["detalle_paciente_id"] = str(pred.index[opciones[0][0]]) if opciones else None
        return True
    limpiar_resultado()
    st.session_state["errores"] = r.errores
    st.session_state["avisos"] = r.avisos
    return False


def cargar_lote_ejemplo(modelo) -> bool:
    return evaluar_series_y_guardar(
        modelo,
        pd.read_csv(EJEMPLO_SERIES),
        "casos de ejemplo (12 pacientes simulados)",
    )
