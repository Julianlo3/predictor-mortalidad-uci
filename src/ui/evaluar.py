"""Pestaña «Evaluar pacientes»: formulario manual multipaciente (tabla horaria) y carga CSV."""
import pandas as pd
import streamlit as st

from src.detalle import (
    formato_porcentaje,
    ordenar_y_filtrar_resultados,
    resumen_lote_resultados,
)
from src.exportacion import csv_detallado_lote, csv_resumen_lote, serializar_csv_excel
from src.formulario import (
    ESPECIFICACION_TABLA,
    MIN_REGISTROS_FORMULARIO,
    combinar_pacientes_manuales,
    guardar_paciente_manual,
    guia_variables_df,
    resumen_pacientes_manuales,
    tabla_desde_serie_ejemplo,
    tabla_inicial_vacia,
)
from src.modelo import NIVELES, UMBRAL_ALERTA
from src.series import COLUMNAS_SERIE, MEDICIONES, ORDEN_PLANTILLA, leer_csv_series
from src.ui.comunes import (
    COLORES,
    EJEMPLO_SERIES,
    PLANTILLA_SERIES,
    evaluar_series_y_guardar,
    limpiar_resultado,
)

MODOS = ("Ingreso manual (formulario)", "Cargar archivo CSV")


def _asegurar_estado_formulario() -> None:
    if "f_tabla_base" not in st.session_state:
        st.session_state["f_tabla_base"] = tabla_inicial_vacia()
    if "f_tabla_version" not in st.session_state:
        st.session_state["f_tabla_version"] = 0
    if "f_pacientes" not in st.session_state:
        st.session_state["f_pacientes"] = {}
    if "f_editando" not in st.session_state:
        st.session_state["f_editando"] = None


def _resetear_editor() -> None:
    for clave in ("f_id_paciente", "f_age", "f_gender", "f_weight"):
        st.session_state.pop(clave, None)
    st.session_state["f_tabla_base"] = tabla_inicial_vacia()
    st.session_state["f_tabla_version"] = st.session_state.get("f_tabla_version", 0) + 1
    st.session_state["f_editando"] = None


def _cargar_paciente_en_editor(icustay: str) -> None:
    registro = st.session_state["f_pacientes"][icustay]
    st.session_state["f_id_paciente"] = registro["icustay"]
    st.session_state["f_age"] = registro["age"]
    st.session_state["f_gender"] = registro["gender"]
    st.session_state["f_weight"] = registro["weight"]
    st.session_state["f_tabla_base"] = registro["tabla"].copy()
    st.session_state["f_tabla_version"] = st.session_state.get("f_tabla_version", 0) + 1
    st.session_state["f_editando"] = icustay
    st.session_state["f_mensaje_ok"] = f"Editando el paciente «{icustay}». Modifique los datos y guarde los cambios."


def _llenar_formulario_ejemplo() -> None:
    df_ej = pd.read_csv(EJEMPLO_SERIES)
    pacientes = st.session_state.get("f_pacientes", {})
    candidatos = ("SINT-03", "SINT-02", "SINT-01", "SINT-06", "SINT-05", "SINT-04")
    elegido = next((c for c in candidatos if f"{c} (ejemplo)" not in pacientes), "SINT-03")
    demograficos, tabla = tabla_desde_serie_ejemplo(df_ej, elegido)
    st.session_state["f_id_paciente"] = demograficos["id_paciente"]
    st.session_state["f_age"] = demograficos["age"]
    st.session_state["f_gender"] = demograficos["gender"]
    st.session_state["f_weight"] = demograficos["weight"]
    st.session_state["f_tabla_base"] = tabla
    st.session_state["f_tabla_version"] = st.session_state.get("f_tabla_version", 0) + 1
    st.session_state["f_editando"] = None


def _limpiar_editor_click() -> None:
    _resetear_editor()
    st.session_state["errores"] = []
    st.session_state["avisos"] = []
    st.session_state.pop("f_mensaje_ok", None)


def _eliminar_paciente_seleccionado() -> None:
    sel = st.session_state.get("f_sel_paciente")
    pacientes = st.session_state.get("f_pacientes", {})
    if sel in pacientes:
        del pacientes[sel]
        if st.session_state.get("f_editando") == sel:
            _resetear_editor()
        st.session_state["f_mensaje_ok"] = f"Paciente «{sel}» eliminado de la lista."


def _vaciar_lista_pacientes() -> None:
    st.session_state["f_pacientes"] = {}
    _resetear_editor()
    st.session_state["errores"] = []
    st.session_state["avisos"] = []
    st.session_state["f_mensaje_ok"] = "Lista de pacientes manuales vaciada."
    limpiar_resultado()


def _editor_tiene_algo(age, gender, weight, tabla_editada: pd.DataFrame) -> bool:
    tiene_med = not tabla_editada.empty and bool(tabla_editada[MEDICIONES].notna().any(axis=1).any())
    return any(v is not None for v in (age, gender, weight)) or tiene_med


def _leer_csv_una_vez(archivo, clave_id: str) -> pd.DataFrame | None:
    if archivo is None or st.session_state.get(clave_id) == archivo.file_id:
        return None
    st.session_state[clave_id] = archivo.file_id
    df, error = leer_csv_series(archivo)
    if error:
        st.session_state["errores"] = [error]
        st.session_state["avisos"] = []
        limpiar_resultado()
        return None
    return df


def _render_formulario(modelo) -> None:
    _asegurar_estado_formulario()
    pacientes = st.session_state["f_pacientes"]
    editando = st.session_state["f_editando"]

    st.markdown(
        f"Ingrese uno o varios pacientes con sus **mediciones clínicas por hora** durante las primeras 48 horas "
        f"(**mínimo {MIN_REGISTROS_FORMULARIO} registros temporales por paciente**). **Se aceptan celdas vacías "
        "(nulos)** cuando una variable no se midió en esa hora. Puede guardar un paciente, agregar más y volver a "
        "editar cualquiera antes o después de calcular el riesgo."
    )

    if mensaje := st.session_state.pop("f_mensaje_ok", None):
        st.success(mensaje)

    if editando:
        st.info(f"✏️ Editando paciente «{editando}». Guarde los cambios o pulse «Nuevo paciente» para cancelar.")

    b1, b2 = st.columns(2)
    b1.button(
        "🧪 Llenar editor con paciente de ejemplo",
        on_click=_llenar_formulario_ejemplo,
        use_container_width=True,
        help="Carga las mediciones simuladas por hora del paciente sintético SINT-03 (perfil crítico).",
    )
    b2.button(
        "➕ Nuevo paciente (limpiar editor)",
        on_click=_limpiar_editor_click,
        use_container_width=True,
        help="Limpia el editor para ingresar un paciente nuevo sin borrar los que ya están en la lista.",
    )

    st.markdown("**Datos del paciente**")
    c1, c2, c3, c4 = st.columns(4)
    id_paciente = c1.text_input(
        "Identificador / icustay (opcional)",
        key="f_id_paciente",
        placeholder="Ej. PAC-01 o 282372",
        help="Si lo deja vacío se asignará automáticamente (PAC-01, PAC-02, …).",
    )
    age = c2.number_input(
        "Edad (años)",
        min_value=1.0,
        max_value=120.0,
        value=None,
        step=1.0,
        format="%.1f",
        key="f_age",
        help="Edad al ingresar a la UCI. Obligatoria. Si es mayor a 90 años se truncará a 90, igual que en el entrenamiento.",
    )
    gender = c3.selectbox(
        "Género",
        [1, 2],
        index=None,
        key="f_gender",
        placeholder="Seleccione",
        format_func=lambda g: f"{g}",
        help="Codificación del dataset original (1 o 2). Obligatorio.",
    )
    weight = c4.number_input(
        "Peso (kg, opcional)",
        min_value=15.0,
        max_value=400.0,
        value=None,
        step=0.5,
        format="%.1f",
        key="f_weight",
        help="Peso del paciente en kilogramos. Puede dejarse vacío (nulo).",
    )

    st.markdown("**Mediciones por hora (primeras 48 horas)**")
    with st.expander("📖 Guía de variables y niveles normales de referencia (se aceptan nulos)"):
        st.table(guia_variables_df().style.hide(axis="index"))
        st.caption(
            "Pase el mouse sobre el encabezado de cada columna en la tabla inferior para ver su descripción. "
            "Puede dejar celdas vacías cuando una variable no se haya medido en esa hora."
        )

    config_columnas = {
        c.columna_dataset: st.column_config.NumberColumn(
            c.etiqueta,
            help=f"{c.descripcion} Nivel normal de referencia: {c.rango_normal}.",
            min_value=c.min_val,
            max_value=c.max_val,
            step=c.step,
            format=c.formato,
        )
        for c in ESPECIFICACION_TABLA
    }

    tabla_editada = st.data_editor(
        st.session_state["f_tabla_base"],
        key=f"editor_horas_{st.session_state['f_tabla_version']}",
        column_config=config_columnas,
        num_rows="dynamic",
        use_container_width=True,
        hide_index=True,
    )

    filas_con_datos = int(tabla_editada[MEDICIONES].notna().any(axis=1).sum()) if not tabla_editada.empty else 0
    st.caption(
        f"Registros temporales con mediciones en el editor: **{filas_con_datos}** "
        f"(mínimo requerido: {MIN_REGISTROS_FORMULARIO}; puede agregar o eliminar filas usando los controles de la tabla)."
    )

    a1, a2 = st.columns(2)
    etiqueta_guardar = "💾 Guardar cambios del paciente" if editando else "➕ Guardar paciente en la lista"
    clic_guardar = a1.button(etiqueta_guardar, use_container_width=True)
    etiqueta_calcular = (
        f"📊 Calcular riesgo ({len(pacientes)} en lista)" if pacientes else "📊 Calcular riesgo"
    )
    clic_calcular = a2.button(etiqueta_calcular, type="primary", use_container_width=True)

    if clic_guardar:
        id_guardado, errores = guardar_paciente_manual(
            pacientes, id_paciente, age, gender, weight, tabla_editada, editando_id=editando
        )
        if errores:
            st.session_state["errores"] = errores
            st.session_state["avisos"] = []
        else:
            st.session_state["errores"] = []
            accion = "actualizado" if editando else "agregado a la lista"
            st.session_state["f_mensaje_ok"] = (
                f"Paciente «{id_guardado}» {accion}. Puede ingresar otro paciente, editar uno existente o pulsar "
                "«Calcular riesgo»."
            )
            _resetear_editor()
            st.rerun()

    if clic_calcular:
        # Si hay datos en el editor, se validan y guardan/actualizan primero antes de evaluar toda la lista
        if _editor_tiene_algo(age, gender, weight, tabla_editada) or not pacientes:
            id_guardado, errores = guardar_paciente_manual(
                pacientes, id_paciente, age, gender, weight, tabla_editada, editando_id=editando
            )
            if errores:
                st.session_state["errores"] = errores
                st.session_state["avisos"] = []
                limpiar_resultado()
            else:
                st.session_state["f_editando"] = None
                df_todos = combinar_pacientes_manuales(pacientes)
                evaluar_series_y_guardar(
                    modelo,
                    df_todos,
                    f"ingreso manual ({len(pacientes)} paciente{'s' if len(pacientes) != 1 else ''})",
                )
                _resetear_editor()
                st.rerun()
        else:
            df_todos = combinar_pacientes_manuales(pacientes)
            evaluar_series_y_guardar(
                modelo,
                df_todos,
                f"ingreso manual ({len(pacientes)} paciente{'s' if len(pacientes) != 1 else ''})",
            )

    if pacientes:
        st.divider()
        st.markdown(f"**Pacientes guardados manualmente ({len(pacientes)})**")
        st.dataframe(resumen_pacientes_manuales(pacientes), use_container_width=True, hide_index=True)

        ids_guardados = list(pacientes.keys())
        s1, s2, s3, s4 = st.columns([2, 1, 1, 1])
        seleccionado = s1.selectbox(
            "Seleccionar paciente",
            ids_guardados,
            key="f_sel_paciente",
            label_visibility="collapsed",
        )
        s2.button(
            "✏️ Editar",
            on_click=_cargar_paciente_en_editor,
            args=(seleccionado,),
            use_container_width=True,
            help="Carga los datos y la tabla horaria de este paciente en el editor para modificarlos.",
        )
        s3.button(
            "🗑️ Eliminar",
            on_click=_eliminar_paciente_seleccionado,
            use_container_width=True,
            help="Elimina el paciente seleccionado de la lista manual.",
        )
        s4.button(
            "🧹 Vaciar lista",
            on_click=_vaciar_lista_pacientes,
            use_container_width=True,
            help="Elimina todos los pacientes ingresados manualmente.",
        )


def _render_csv(modelo) -> None:
    st.markdown(
        "Suba un archivo **`.csv`** con **una fila por cada momento de registro** en las primeras 48 horas, con las "
        "variables clínicas originales del dataset. La aplicación calcula automáticamente todas las variables internas "
        "del modelo. Para evaluar uno o varios pacientes, incluya la columna `icustay` (identificador de estancia en UCI)."
    )
    with st.expander("📖 Columnas esperadas del archivo CSV (18 columnas del dataset original)"):
        descripciones = {
            "icustay": "Identificador único de estancia en UCI (también se acepta id_paciente; opcional si hay un solo paciente)",
            **COLUMNAS_SERIE,
            "height": "Estatura en cm (del dataset original; se acepta en el CSV pero no se tiene en cuenta para el modelado)",
            "day": "Día de registro, 1 o 2 (del dataset original; se acepta en el CSV pero no se tiene en cuenta para el modelado)",
            "mortality": "Variable objetivo 0/1 (del dataset original; se acepta en el CSV pero no se tiene en cuenta para el modelado)",
        }
        st.table(
            pd.DataFrame({
                "Columna": ORDEN_PLANTILLA,
                "Descripción": [descripciones[c] for c in ORDEN_PLANTILLA],
            }).style.hide(axis="index")
        )
        st.caption(
            "Obligatorias: hours, age y gender. Las celdas vacías (nulos) están permitidas. La plantilla descargable "
            "incluye las 18 columnas exactas del dataset original en su mismo orden; height, day y mortality son "
            "opcionales y, si vienen en el archivo, se descartan con aviso antes del modelado. Las edades mayores a "
            "90 años se truncan a 90."
        )

    archivo = st.file_uploader(
        "Archivo CSV con mediciones por hora",
        type=["csv"],
        label_visibility="collapsed",
        key="subida_csv",
    )
    b1, b2 = st.columns(2)
    b1.download_button(
        "📄 Descargar plantilla CSV",
        PLANTILLA_SERIES.read_bytes(),
        file_name="plantilla_series_horarias.csv",
        mime="text/csv",
        use_container_width=True,
        help="Archivo CSV vacío con las 18 columnas exactas del dataset original en su mismo orden.",
    )
    if b2.button(
        "🧪 Cargar pacientes sintéticos de ejemplo",
        use_container_width=True,
        help="Evalúa las mediciones hora a hora de 12 pacientes sintéticos (no son datos reales).",
    ):
        evaluar_series_y_guardar(modelo, pd.read_csv(EJEMPLO_SERIES), "pacientes sintéticos de ejemplo (series por hora)")

    datos = _leer_csv_una_vez(archivo, "id_csv")
    if datos is not None:
        evaluar_series_y_guardar(modelo, datos, f"archivo CSV «{archivo.name}»")


def _estilo_tabla_resultados(tabla: pd.DataFrame):
    styler = (
        tabla.style.format({"Probabilidad": formato_porcentaje})
        .map(lambda v: f"color: {COLORES.get(v, 'inherit')}; font-weight: 600", subset=["Nivel de riesgo"])
        .map(lambda v: "font-weight: 600" if v == "Sí" else "color: gray", subset=["Alerta"])
    )
    if "Observaciones" in tabla.columns:
        styler = styler.map(
            lambda v: "color: gray" if v == "—" else "color: #8A5300",
            subset=["Observaciones"],
        )
    return styler


def _render_resultados() -> None:
    for e in st.session_state.get("errores", []):
        st.error(e)
    for a in st.session_state.get("avisos", []):
        st.info(a)

    pred = st.session_state.get("pred")
    if pred is None:
        st.caption("Ingrese los datos o cargue los pacientes de ejemplo para ver los resultados.")
        return

    meta = st.session_state.get("meta")
    resumen = resumen_lote_resultados(pred, meta)

    st.subheader("2. Resultados")
    st.caption(f"Origen: {st.session_state['origen']}")
    m = st.columns(4)
    m[0].metric("Pacientes evaluados", resumen["total"])
    for i, nivel in enumerate(NIVELES, start=1):
        m[i].metric(f"Riesgo {nivel.lower()}", resumen["por_nivel"][nivel])

    detalle_medio = ""
    if resumen["medio_sin_alerta"] > 0:
        detalle_medio = (
            f" · {resumen['medio_sin_alerta']} en riesgo medio sin alerta "
            f"(< {formato_porcentaje(UMBRAL_ALERTA)})"
        )
    st.markdown(
        f"**Pacientes con alerta (≥ {formato_porcentaje(UMBRAL_ALERTA)}):** "
        f"{resumen['con_alerta']} de {resumen['total']}{detalle_medio}"
    )

    niveles_sel: list[str] | None = None
    solo_alerta = False
    if len(pred) > 1:
        f1, f2 = st.columns([3, 1], vertical_alignment="bottom")
        niveles_sel = f1.multiselect(
            "Filtrar por nivel de riesgo",
            list(NIVELES),
            default=list(NIVELES),
            key="res_filtro_niveles",
        )
        solo_alerta = f2.checkbox("Solo con alerta", value=False, key="res_solo_alerta")

    tabla = ordenar_y_filtrar_resultados(pred, meta=meta, niveles=niveles_sel, solo_alerta=solo_alerta)
    if tabla.empty:
        st.info("Ningún paciente coincide con los filtros seleccionados. Ajuste los filtros para ver resultados.")
    else:
        if len(tabla) < len(pred):
            st.caption(f"Mostrando {len(tabla)} de {len(pred)} pacientes evaluados.")
        config_res = {
            "Registros (48 h)": st.column_config.NumberColumn(
                "Registros (48 h)",
                help="Cantidad de registros temporales válidos usados en las primeras 48 horas.",
                format="%d",
            ),
            "Observaciones": st.column_config.TextColumn(
                "Observaciones",
                help="Alertas de calidad de datos para este paciente (consulte el detalle en la siguiente pestaña).",
            ),
        }
        st.dataframe(
            _estilo_tabla_resultados(tabla),
            use_container_width=True,
            column_config=config_res,
        )

    salida_resumen = csv_resumen_lote(pred)
    salida_detallada = csv_detallado_lote(pred, meta=meta, X=st.session_state.get("X"))
    d1, d2 = st.columns(2)
    etiqueta_resumen = (
        "Descargar resumen completo (CSV)" if len(tabla) < len(pred) else "Descargar resumen (CSV)"
    )
    d1.download_button(
        etiqueta_resumen,
        serializar_csv_excel(salida_resumen),
        file_name="resultados_riesgo.csv",
        mime="text/csv",
        use_container_width=True,
        help="Archivo CSV limpio con 4 columnas: icustay, Probabilidad, Nivel de riesgo y Alerta.",
    )
    d2.download_button(
        "Descargar lote detallado (CSV)",
        serializar_csv_excel(salida_detallada),
        file_name="resultados_detallados.csv",
        mime="text/csv",
        use_container_width=True,
        help="Incluye registros en 48 h, ventana horaria, observaciones de calidad y variables clínicas clave.",
    )
    st.caption("Para inspeccionar un paciente específico, abra la pestaña «Detalle de un paciente».")


def render_tab_evaluar(modelo) -> None:
    st.subheader("1. Ingrese los datos")
    modo = st.radio(
        "¿Cómo quiere ingresar los datos?",
        MODOS,
        horizontal=True,
        help="Ambos modos reciben las variables clínicas originales por hora y calculan automáticamente las 158 "
             "variables internas que requiere el modelo.",
    )
    if st.session_state.get("ultimo_modo") != modo:
        st.session_state["ultimo_modo"] = modo
        st.session_state["errores"] = []
        st.session_state["avisos"] = []

    if modo == MODOS[0]:
        _render_formulario(modelo)
    else:
        _render_csv(modelo)

    _render_resultados()
