"""Página «Predictor»: ingreso manual multipaciente, carga de CSV, resultados filtrables y exportación."""
import pandas as pd
import streamlit as st

from src.caracteristicas import MIN_PUNTOS
from src.detalle import (
    MIN_REGISTROS_EVOLUCION,
    construir_opciones_pacientes,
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
    resumen_pacientes_manuales,
    tabla_desde_serie_ejemplo,
)
from src.modelo import NIVELES, UMBRAL_ALERTA
from src.referencias import AVISO_FORMULARIO
from src.series import MEDICIONES, leer_csv_series
from src.ui.comunes import (
    COLORES,
    EJEMPLO_SERIES,
    PLANTILLA_SERIES,
    abrir_detalle_paciente,
    borrador_vacio,
    cargar_lote_ejemplo,
    evaluar_series_y_guardar,
    ir_a,
    limpiar_resultado,
    obtener_modelo,
)
from src.ui.estilos import barra_proporcion_riesgo, encabezado_pagina, tarjeta_kpi

MODOS = ("Ingreso manual", "Archivo CSV")


def _sincronizar_widgets_desde_borrador() -> None:
    """Restaura los valores del editor desde f_borrador cuando se regresa desde otra página."""
    borrador = st.session_state["f_borrador"]
    if "w_id_paciente" not in st.session_state:
        st.session_state["w_id_paciente"] = borrador["id_paciente"]
    if "w_age" not in st.session_state:
        st.session_state["w_age"] = borrador["age"]
    if "w_gender" not in st.session_state:
        st.session_state["w_gender"] = borrador["gender"]
    if "w_weight" not in st.session_state:
        st.session_state["w_weight"] = borrador["weight"]


def _resetear_editor() -> None:
    for clave in ("w_id_paciente", "w_age", "w_gender", "w_weight"):
        st.session_state.pop(clave, None)
    st.session_state["f_borrador"] = borrador_vacio()
    st.session_state["f_tabla_version"] = st.session_state.get("f_tabla_version", 0) + 1
    st.session_state["f_editando"] = None


def _cargar_paciente_en_editor(icustay: str) -> None:
    registro = st.session_state["f_pacientes"][icustay]
    st.session_state["f_borrador"] = {
        "id_paciente": registro["icustay"],
        "age": registro["age"],
        "gender": registro["gender"],
        "weight": registro["weight"],
        "tabla": registro["tabla"].copy(),
    }
    st.session_state["w_id_paciente"] = registro["icustay"]
    st.session_state["w_age"] = registro["age"]
    st.session_state["w_gender"] = registro["gender"]
    st.session_state["w_weight"] = registro["weight"]
    st.session_state["f_tabla_version"] = st.session_state.get("f_tabla_version", 0) + 1
    st.session_state["f_editando"] = icustay
    st.session_state.pop("f_mensaje_ok", None)
    st.session_state["errores_entrada"] = []


def _llenar_formulario_ejemplo() -> None:
    df_ej = pd.read_csv(EJEMPLO_SERIES)
    pacientes = st.session_state.get("f_pacientes", {})
    candidatos = ("SINT-03", "SINT-02", "SINT-01", "SINT-06", "SINT-05", "SINT-04")
    elegido = next((c for c in candidatos if f"{c} (ejemplo)" not in pacientes), "SINT-03")
    demograficos, tabla = tabla_desde_serie_ejemplo(df_ej, elegido)
    st.session_state["f_borrador"] = {
        "id_paciente": demograficos["id_paciente"],
        "age": demograficos["age"],
        "gender": demograficos["gender"],
        "weight": demograficos["weight"],
        "tabla": tabla,
    }
    st.session_state["w_id_paciente"] = demograficos["id_paciente"]
    st.session_state["w_age"] = demograficos["age"]
    st.session_state["w_gender"] = demograficos["gender"]
    st.session_state["w_weight"] = demograficos["weight"]
    st.session_state["f_tabla_version"] = st.session_state.get("f_tabla_version", 0) + 1
    st.session_state["f_editando"] = None
    st.session_state["errores_entrada"] = []


def _limpiar_editor_click() -> None:
    _resetear_editor()
    st.session_state["errores_entrada"] = []
    st.session_state.pop("f_mensaje_ok", None)


def _eliminar_paciente_seleccionado() -> None:
    sel = st.session_state.get("w_sel_paciente")
    pacientes = st.session_state.get("f_pacientes", {})
    if sel in pacientes:
        del pacientes[sel]
        if st.session_state.get("f_editando") == sel:
            _resetear_editor()
        st.session_state["f_mensaje_ok"] = f"Paciente «{sel}» eliminado de la lista."


def _vaciar_lista_pacientes() -> None:
    st.session_state["f_pacientes"] = {}
    _resetear_editor()
    st.session_state["errores_entrada"] = []
    st.session_state["f_mensaje_ok"] = "Lista de pacientes vaciada."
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
        st.session_state["errores_entrada"] = [error]
        st.session_state["avisos"] = []
        limpiar_resultado()
        return None
    st.session_state["errores_entrada"] = []
    return df


def _mostrar_errores_entrada() -> None:
    errores = st.session_state.get("errores_entrada") or st.session_state.get("errores") or []
    for err in errores:
        st.error(err)


def _render_formulario(modelo) -> None:
    _sincronizar_widgets_desde_borrador()
    pacientes = st.session_state["f_pacientes"]
    editando = st.session_state["f_editando"]

    with st.container(border=True):
        h1, h2, h3 = st.columns([2.3, 1.4, 1.0], vertical_alignment="center")
        with h1:
            st.markdown("**:material/edit_note: Datos del paciente y mediciones por hora**")
        h2.button(
            "Cargar paciente de ejemplo",
            type="tertiary",
            icon=":material/person_add:",
            on_click=_llenar_formulario_ejemplo,
            use_container_width=True,
            help="Carga en el editor un caso simulado de ejemplo (no corresponde a un paciente real).",
        )
        h3.button(
            "Limpiar editor",
            type="tertiary",
            icon=":material/restart_alt:",
            on_click=_limpiar_editor_click,
            use_container_width=True,
            help="Limpia los campos del editor sin eliminar los pacientes ya guardados en la lista.",
        )

        st.caption(
            f"Registre las mediciones de las primeras 48 horas (mínimo {MIN_REGISTROS_FORMULARIO} momentos distintos "
            "por paciente). Puede dejar en blanco cualquier variable no medida en esa hora."
        )

        st.warning(AVISO_FORMULARIO)

        if mensaje := st.session_state.pop("f_mensaje_ok", None):
            st.success(mensaje)

        if editando:
            st.badge(f"Editando: {editando}", color="blue")
            st.info(
                f"Editando al paciente «{editando}». Guarde los cambios o pulse «Cancelar edición» para descartarlos."
            )

        c1, c2, c3, c4 = st.columns(4)
        id_paciente = c1.text_input(
            "Identificador del paciente (opcional)",
            key="w_id_paciente",
            placeholder="Ej. PAC-01 o 282372",
            help="Opcional. Si lo deja vacío se asignará uno automático (PAC-01, PAC-02, …).",
        )
        age = c2.number_input(
            "Edad (años)",
            min_value=1.0,
            max_value=120.0,
            value=None,
            step=1.0,
            format="%.1f",
            key="w_age",
            help="Obligatoria. Las edades mayores a 90 años se ajustan a 90, como en los datos de entrenamiento.",
        )
        gender = c3.selectbox(
            "Género",
            [1, 2],
            index=None,
            key="w_gender",
            placeholder="Seleccione",
            format_func=lambda g: f"{g}",
            help="Obligatorio. Codificación numérica de MIMIC-III (1 o 2).",
        )
        weight = c4.number_input(
            "Peso (kg, opcional)",
            min_value=15.0,
            max_value=400.0,
            value=None,
            step=0.5,
            format="%.1f",
            key="w_weight",
            help="Opcional, en kilogramos.",
        )

        config_columnas = {
            c.columna_dataset: st.column_config.NumberColumn(
                c.etiqueta,
                help=f"{c.descripcion} Referencia habitual: {c.rango_normal}.",
                min_value=c.min_val,
                max_value=c.max_val,
                step=c.step,
                format=c.formato,
            )
            for c in ESPECIFICACION_TABLA
        }

        tabla_editada = st.data_editor(
            st.session_state["f_borrador"]["tabla"],
            key=f"editor_horas_{st.session_state['f_tabla_version']}",
            column_config=config_columnas,
            num_rows="dynamic",
            use_container_width=True,
            hide_index=True,
        )

        # Persistir borrador para conservar datos al visitar otras páginas
        st.session_state["f_borrador"] = {
            "id_paciente": id_paciente,
            "age": age,
            "gender": gender,
            "weight": weight,
            "tabla": tabla_editada.copy(),
        }

        filas_con_datos = int(tabla_editada[MEDICIONES].notna().any(axis=1).sum()) if not tabla_editada.empty else 0
        st.caption(
            f"Filas con mediciones: **{filas_con_datos}** (mínimo requerido: {MIN_REGISTROS_FORMULARIO}). "
            "Pase el cursor sobre los encabezados para ver el rango de referencia."
        )

        _mostrar_errores_entrada()

        clic_guardar = False
        clic_calcular_rapido = False
        if editando:
            e1, e2 = st.columns([2, 1])
            clic_guardar = e1.button(
                "Guardar cambios", type="secondary", icon=":material/save:", use_container_width=True
            )
            e2.button(
                "Cancelar edición",
                type="tertiary",
                icon=":material/close:",
                on_click=_limpiar_editor_click,
                use_container_width=True,
            )
        elif not pacientes:
            a1, a2 = st.columns(2)
            clic_guardar = a1.button(
                "Guardar en la lista", type="secondary", icon=":material/save:", use_container_width=True
            )
            clic_calcular_rapido = a2.button(
                "Calcular riesgo", type="primary", icon=":material/calculate:", use_container_width=True
            )
        else:
            clic_guardar = st.button("Guardar en la lista", type="secondary", icon=":material/save:")

        if clic_guardar:
            id_guardado, errores = guardar_paciente_manual(
                pacientes, id_paciente, age, gender, weight, tabla_editada, editando_id=editando
            )
            if errores:
                st.session_state["errores_entrada"] = errores
                st.rerun()
            else:
                st.session_state["errores_entrada"] = []
                accion = "actualizado" if editando else "agregado a la lista"
                st.session_state["f_mensaje_ok"] = f"Paciente «{id_guardado}» {accion}."
                _resetear_editor()
                st.rerun()

    clic_calcular_lote = False
    if pacientes:
        with st.container(border=True):
            st.markdown(f"**:material/groups: Pacientes en lista ({len(pacientes)})**")
            st.dataframe(resumen_pacientes_manuales(pacientes), use_container_width=True, hide_index=True)

            ids_guardados = list(pacientes.keys())
            s1, s2, s3, s4 = st.columns([2.1, 0.95, 0.95, 1.15], vertical_alignment="bottom")
            seleccionado = s1.selectbox(
                "Paciente guardado",
                ids_guardados,
                key="w_sel_paciente",
                label_visibility="collapsed",
            )
            s2.button(
                "Editar",
                type="secondary",
                icon=":material/edit:",
                on_click=_cargar_paciente_en_editor,
                args=(seleccionado,),
                use_container_width=True,
                help="Carga los datos y la tabla horaria de este paciente en el editor.",
            )
            s3.button(
                "Eliminar",
                type="tertiary",
                icon=":material/delete:",
                on_click=_eliminar_paciente_seleccionado,
                use_container_width=True,
                help="Elimina el paciente seleccionado de la lista.",
            )
            with s4:
                with st.popover("Vaciar lista", icon=":material/delete_sweep:", use_container_width=True):
                    st.caption("Se eliminarán todos los pacientes manuales y los resultados en pantalla.")
                    st.button(
                        "Confirmar vaciado",
                        type="secondary",
                        on_click=_vaciar_lista_pacientes,
                        use_container_width=True,
                    )

            clic_calcular_lote = st.button(
                f"Calcular riesgo del lote ({len(pacientes)})",
                type="primary",
                icon=":material/calculate:",
                use_container_width=True,
                help="Evalúa todos los pacientes en la lista (si el editor tiene datos nuevos, también se validan e incluyen).",
            )

    if clic_calcular_rapido or clic_calcular_lote:
        if _editor_tiene_algo(age, gender, weight, tabla_editada) or not pacientes:
            _, errores = guardar_paciente_manual(
                pacientes, id_paciente, age, gender, weight, tabla_editada, editando_id=editando
            )
            if errores:
                limpiar_resultado()
                st.session_state["errores_entrada"] = errores
                st.rerun()
            else:
                st.session_state["errores_entrada"] = []
                df_todos = combinar_pacientes_manuales(pacientes)
                evaluar_series_y_guardar(
                    modelo,
                    df_todos,
                    f"ingreso manual ({len(pacientes)} paciente{'s' if len(pacientes) != 1 else ''})",
                )
                _resetear_editor()
                st.rerun()
        else:
            st.session_state["errores_entrada"] = []
            df_todos = combinar_pacientes_manuales(pacientes)
            evaluar_series_y_guardar(
                modelo,
                df_todos,
                f"ingreso manual ({len(pacientes)} paciente{'s' if len(pacientes) != 1 else ''})",
            )


def _render_csv(modelo) -> None:
    with st.container(border=True):
        st.markdown("**:material/upload_file: Cargar archivo CSV con mediciones por hora**")
        st.caption(
            "Suba un archivo `.csv` con una fila por momento de registro en las primeras 48 horas. "
            "Columnas obligatorias: `hours`, `age` y `gender` (incluya `icustay` para evaluar varios pacientes)."
        )
        archivo = st.file_uploader(
            "Archivo CSV con mediciones por hora",
            type=["csv"],
            label_visibility="collapsed",
            key="subida_csv",
        )
        b1, b2, b3 = st.columns([1.2, 1.35, 1.0])
        b1.download_button(
            "Descargar plantilla CSV",
            PLANTILLA_SERIES.read_bytes(),
            file_name="plantilla_series_horarias.csv",
            mime="text/csv",
            icon=":material/download:",
            use_container_width=True,
            help="Plantilla CSV vacía con las 18 columnas compatibles con MIMIC-III.",
        )
        if b2.button(
            "Cargar pacientes de ejemplo",
            type="secondary",
            icon=":material/science:",
            use_container_width=True,
            help="Evalúa 12 casos simulados de prueba (no corresponden a pacientes reales).",
        ):
            st.session_state["errores_entrada"] = []
            cargar_lote_ejemplo(modelo)
        if b3.button(
            "Ver guía de columnas",
            type="tertiary",
            icon=":material/menu_book:",
            use_container_width=True,
        ):
            ir_a("variables")

        datos = _leer_csv_una_vez(archivo, "id_csv")
        if datos is not None:
            evaluar_series_y_guardar(modelo, datos, f"archivo CSV «{archivo.name}»")

        _mostrar_errores_entrada()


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


def texto_lote_pocos_registros(resumen: dict) -> str | None:
    """Advertencia general cuando el lote incluye pacientes con muy pocos registros."""
    pocos, muy_pocos = resumen["pocos_registros"], resumen["sin_evolucion"]
    if not pocos:
        return None
    texto = (
        f"Pacientes con menos de {MIN_PUNTOS} registros: {pocos} de {resumen['total']}. Sus resultados son menos "
        "confiables, y un riesgo bajo no significa que el paciente esté bien."
    )
    if muy_pocos:
        texto += f" De ellos, {muy_pocos} con menos de {MIN_REGISTROS_EVOLUCION} registros: son los menos confiables."
    return texto + " Consulte la advertencia de cada paciente en su detalle."


def _render_resultados() -> None:
    pred = st.session_state.get("pred")
    if pred is None:
        st.caption("Ingrese un paciente o cargue los casos de ejemplo para ver los resultados.")
        return

    meta = st.session_state.get("meta")
    resumen = resumen_lote_resultados(pred, meta)

    st.divider()
    r_izq, r_der = st.columns([3, 1], vertical_alignment="center")
    with r_izq:
        st.markdown("### :material/assessment: Resultados de la evaluación")
        st.caption(f"Origen: {st.session_state['origen']}")
    with r_der:
        st.button(
            "Limpiar resultados",
            type="tertiary",
            icon=":material/close:",
            on_click=limpiar_resultado,
            use_container_width=True,
        )

    if advertencia := texto_lote_pocos_registros(resumen):
        st.warning(advertencia)

    avisos = st.session_state.get("avisos", [])
    if len(avisos) == 1:
        st.info(avisos[0])
    elif len(avisos) > 1:
        with st.expander(f"Avisos de procesamiento y limpieza ({len(avisos)})", expanded=False):
            st.markdown("\n".join(f"- {a}" for a in avisos))

    n_bajo = resumen["por_nivel"]["Bajo"]
    n_medio = resumen["por_nivel"]["Medio"]
    n_alto = resumen["por_nivel"]["Alto"]

    cols_kpi = st.columns(4)
    with cols_kpi[0]:
        tarjeta_kpi("Pacientes evaluados", resumen["total"], "Lote actual", acento="#0F6CBD")
    with cols_kpi[1]:
        tarjeta_kpi("Riesgo bajo", n_bajo, "< 10,0 %", acento="#2E8B57", colorear_valor=True)
    with cols_kpi[2]:
        tarjeta_kpi("Riesgo medio", n_medio, "10,0 – 30,0 %", acento="#E08A1E", colorear_valor=True)
    with cols_kpi[3]:
        tarjeta_kpi("Riesgo alto", n_alto, "≥ 30,0 %", acento="#C0392B", colorear_valor=True)

    barra_proporcion_riesgo(n_bajo, n_medio, n_alto)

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

    filtros_guardados = st.session_state.get("res_filtros", {"niveles": list(NIVELES), "solo_alerta": False})
    niveles_sel: list[str] | None = None
    solo_alerta = False
    if len(pred) > 1:
        f1, f2 = st.columns([3, 1], vertical_alignment="bottom")
        niveles_sel = f1.multiselect(
            "Filtrar por nivel de riesgo",
            list(NIVELES),
            default=filtros_guardados["niveles"],
            key="res_filtro_niveles",
        )
        solo_alerta = f2.toggle(
            "Solo con alerta",
            value=filtros_guardados["solo_alerta"],
            key="res_solo_alerta",
        )
        st.session_state["res_filtros"] = {"niveles": niveles_sel, "solo_alerta": solo_alerta}

    tabla = ordenar_y_filtrar_resultados(pred, meta=meta, niveles=niveles_sel, solo_alerta=solo_alerta)
    if tabla.empty:
        st.info("Ningún paciente coincide con los filtros seleccionados. Ajuste los filtros para ver resultados.")
    else:
        if len(tabla) < len(pred):
            st.caption(f"Mostrando {len(tabla)} de {len(pred)} pacientes evaluados.")
        config_res = {
            "Registros (48 h)": st.column_config.NumberColumn(
                "Registros (48 h)",
                help="Cantidad de registros temporales válidos en las primeras 48 horas.",
                format="%d",
            ),
            "Observaciones": st.column_config.TextColumn(
                "Observaciones",
                help="Alertas de calidad de datos para este paciente.",
            ),
        }
        st.dataframe(
            _estilo_tabla_resultados(tabla),
            use_container_width=True,
            column_config=config_res,
        )

    opciones = construir_opciones_pacientes(pred)
    posiciones = [pos for pos, _ in opciones]
    etiquetas_por_pos = dict(opciones)
    j1, j2 = st.columns([2.4, 1.4], vertical_alignment="bottom")
    pos_elegida = j1.selectbox(
        "Inspeccionar paciente en detalle",
        posiciones,
        format_func=lambda i: etiquetas_por_pos[i],
        key=f"w_salto_detalle_{st.session_state.get('lote_version', 0)}",
    )
    if j2.button(
        "Abrir detalle y explicabilidad",
        type="primary",
        icon=":material/person_search:",
        use_container_width=True,
    ):
        abrir_detalle_paciente(str(pred.index[pos_elegida]))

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
        icon=":material/download:",
        use_container_width=True,
        help="Archivo CSV con 4 columnas: icustay, Probabilidad, Nivel de riesgo y Alerta.",
    )
    d2.download_button(
        "Descargar lote detallado (CSV)",
        serializar_csv_excel(salida_detallada),
        file_name="resultados_detallados.csv",
        mime="text/csv",
        icon=":material/download:",
        use_container_width=True,
        help="Incluye registros en 48 h, ventana horaria, observaciones de calidad y variables clínicas clave.",
    )


def render_predictor(modelo=None) -> None:
    if modelo is None:
        modelo = obtener_modelo()

    top_izq, top_der = st.columns([3.2, 1.15], vertical_alignment="bottom")
    with top_izq:
        encabezado_pagina(
            "Evaluación",
            "Predictor de riesgo",
            "Ingrese pacientes manualmente por hora o cargue un archivo CSV para estimar la probabilidad de mortalidad.",
        )
    with top_der:
        if st.button("Guía de variables", type="tertiary", icon=":material/menu_book:", use_container_width=True):
            ir_a("variables")

    modo_actual = st.session_state.get("pred_modo", MODOS[0])
    modo = st.segmented_control(
        "Método de ingreso",
        MODOS,
        default=modo_actual,
        help="Con las mismas mediciones, ambos métodos dan el mismo resultado. Si ingresa solo algunas horas, el resultado es aproximado.",
    )
    if modo is None:
        modo = modo_actual
    if st.session_state.get("pred_modo") != modo:
        st.session_state["pred_modo"] = modo
        st.session_state["errores_entrada"] = []

    if modo == MODOS[0]:
        _render_formulario(modelo)
    else:
        _render_csv(modelo)

    _render_resultados()


render_tab_evaluar = render_predictor
