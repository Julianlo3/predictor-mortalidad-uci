"""Lógica de resumen de resultados, contexto individual y tabla del detalle del paciente."""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.caracteristicas import MIN_PUNTOS
from src.modelo import CORTES_RIESGO, NIVELES, UMBRAL_ALERTA
from src.referencias import VARIABLES_DETALLE
from src.series import EDAD_MAX_ENTRENAMIENTO, EDAD_MIN_ADULTO, MEDICIONES

MORTALIDAD_POR_NIVEL = {"Bajo": "3,8 %", "Medio": "18,5 %", "Alto": "51,1 %"}
UMBRAL_DATOS_INCOMPLETOS = 5  # menos de 5 de las 11 variables clave con dato
MIN_REGISTROS_EVOLUCION = 3   # con menos registros no se puede ver cómo evolucionó el paciente


@dataclass(frozen=True)
class AvisoClinico:
    nivel: str   # "warning" o "info"
    codigo: str  # identificador estable para pruebas y UI
    texto: str


@dataclass(frozen=True)
class ContextoPaciente:
    n_registros: int | None
    hora_min: float | None
    hora_max: float | None
    cobertura_horas: str
    edad_modelo: float | None
    edad_original: float | None
    edad_truncada: bool
    edad_menor_15: bool
    variables_medidas: int | None
    total_variables_clinicas: int
    variables_detalle_disponibles: int
    total_variables_detalle: int
    sin_complejidad: bool
    sin_glasgow: bool
    sin_ult12: bool
    sin_signos_vitales: bool
    n_presion_invertida: int
    n_fuera_rango: int
    n_descartadas_fisiologicas: int
    n_filas_fuera_48h: int
    zona_riesgo_texto: str
    avisos: tuple[AvisoClinico, ...]


def formato_porcentaje(p: float) -> str:
    return f"{100 * float(p):.1f} %".replace(".", ",")


def formato_numero_es(valor: float, decimales: int = 1) -> str:
    return f"{float(valor):.{decimales}f}".replace(".", ",")


def _formato_valor_compacto(valor: float) -> str:
    v = float(valor)
    if np.isclose(v, round(v)):
        return str(int(round(v)))
    return f"{v:.1f}".replace(".", ",")


def formato_rango_horas(h_min: float | None, h_max: float | None) -> str:
    if h_min is None or h_max is None or pd.isna(h_min) or pd.isna(h_max):
        return "—"
    if np.isclose(float(h_min), float(h_max)):
        return f"{_formato_valor_compacto(h_min)} h"
    return f"{_formato_valor_compacto(h_min)} – {_formato_valor_compacto(h_max)} h"


def describir_zona_riesgo(probabilidad: float, nivel: str, alerta: bool) -> str:
    """Explica en qué tramo exacto de cortes y umbral de alerta cae el paciente."""
    bajo_txt = formato_porcentaje(CORTES_RIESGO[0])
    alto_txt = formato_porcentaje(CORTES_RIESGO[1])
    alerta_txt = formato_porcentaje(UMBRAL_ALERTA)
    if nivel == "Bajo":
        return f"Riesgo bajo (< {bajo_txt}): por debajo del umbral de alerta ({alerta_txt})."
    if nivel == "Medio" and not alerta:
        return (
            f"Riesgo medio sin alerta ({bajo_txt} – {alerta_txt}): supera el corte de riesgo medio, "
            f"pero está por debajo del umbral de alerta ({alerta_txt})."
        )
    if nivel == "Medio" and alerta:
        return (
            f"Riesgo medio con alerta ({alerta_txt} – {alto_txt}): supera el umbral de alerta clínica "
            f"({alerta_txt}) dentro de la franja de riesgo medio."
        )
    return (
        f"Riesgo alto (≥ {alto_txt}) con alerta: supera el umbral de alerta ({alerta_txt}) "
        f"y el corte de riesgo alto ({alto_txt})."
    )


def texto_pocos_registros(n_registros: int) -> str:
    """Advertencia de confiabilidad según la evidencia disponible para esa cantidad de registros."""
    inicio = f"Este paciente tiene {n_registros} registro(s) en 48 h (menos de {MIN_PUNTOS}). "
    if n_registros < MIN_REGISTROS_EVOLUCION:
        return inicio + (
            "El resultado es poco confiable: con menos de 3 registros, en la evaluación recibieron alerta solo "
            "26 de 63 fallecidos (41 %), frente al 77 % con 20 registros o más. Un riesgo bajo no significa que "
            "el paciente esté bien."
        )
    return inicio + (
        "El resultado es aproximado: no se calculan las medidas de complejidad temporal y hubo muy pocos "
        "pacientes con 3 a 19 registros para medir bien el desempeño. Un riesgo bajo no significa que el "
        "paciente esté bien."
    )


def observaciones_paciente(fila_meta: pd.Series | None) -> list[str]:
    """Etiquetas breves de calidad de datos para la tabla de resultados."""
    if fila_meta is None:
        return []
    etiquetas: list[str] = []
    if bool(fila_meta.get("sin_glasgow", False)):
        etiquetas.append("Sin Glasgow")
    if bool(fila_meta.get("sin_complejidad", False)):
        etiquetas.append(f"< {MIN_PUNTOS} reg.")
    if bool(fila_meta.get("sin_ult12", False)):
        etiquetas.append("Sin últ. 12 h")
    if bool(fila_meta.get("sin_signos_vitales", False)):
        etiquetas.append("Sin FC")
    if bool(fila_meta.get("edad_truncada", False)):
        etiquetas.append("Edad > 90")
    if bool(fila_meta.get("edad_menor_15", False)):
        etiquetas.append("Edad < 15")
    if int(fila_meta.get("n_descartadas_fisiologicas", 0)) > 0:
        etiquetas.append("Valores descartados")
    return etiquetas


def _orden_posiciones_por_riesgo(pred: pd.DataFrame) -> list[int]:
    """Devuelve índices posicionales ordenados por probabilidad descendente (desempate por icustay)."""
    if pred.empty:
        return []
    claves = pd.DataFrame({
        "_pos": np.arange(len(pred), dtype=int),
        "_prob": pred["probabilidad"].to_numpy(dtype=float),
        "_id": [str(idx) for idx in pred.index],
    })
    ordenado = claves.sort_values(
        by=["_prob", "_id"],
        ascending=[False, True],
        kind="mergesort",
    )
    return ordenado["_pos"].tolist()


def construir_opciones_pacientes(pred: pd.DataFrame) -> list[tuple[int, str]]:
    """Lista ordenada de (posición_en_pred, etiqueta_legible) para el selector del detalle."""
    opciones: list[tuple[int, str]] = []
    for pos in _orden_posiciones_por_riesgo(pred):
        fila = pred.iloc[pos]
        id_pac = str(pred.index[pos])
        p = float(fila["probabilidad"])
        nivel = str(fila["nivel_riesgo"])
        alerta = bool(fila["alerta"])
        sufijo = " · Alerta" if alerta else ""
        etiqueta = f"{id_pac} — {formato_porcentaje(p)} · {nivel}{sufijo}"
        opciones.append((pos, etiqueta))
    return opciones


def ordenar_y_filtrar_resultados(
    pred: pd.DataFrame,
    meta: pd.DataFrame | None = None,
    niveles: list[str] | tuple[str, ...] | None = None,
    solo_alerta: bool = False,
) -> pd.DataFrame:
    """Construye la tabla de resultados en pantalla ordenada por riesgo y filtrable."""
    orden = _orden_posiciones_por_riesgo(pred)
    pred_ord = pred.iloc[orden]
    datos: dict[str, object] = {
        "Probabilidad": pred_ord["probabilidad"].to_numpy(dtype=float),
        "Nivel de riesgo": pred_ord["nivel_riesgo"].astype(str).to_numpy(),
        "Alerta": np.where(pred_ord["alerta"].to_numpy(dtype=bool), "Sí", "No"),
    }

    if meta is not None and len(meta) == len(pred):
        meta_ord = meta.iloc[orden]
        datos["Registros (48 h)"] = meta_ord["n_registros"].to_numpy(dtype=int)
        obs = [
            " · ".join(etiquetas) if (etiquetas := observaciones_paciente(meta_ord.iloc[i])) else "—"
            for i in range(len(meta_ord))
        ]
        datos["Observaciones"] = obs

    tabla = pd.DataFrame(datos, index=pred_ord.index)
    tabla.index.name = "icustay"

    if niveles is not None:
        tabla = tabla[tabla["Nivel de riesgo"].isin(niveles)]
    if solo_alerta:
        tabla = tabla[tabla["Alerta"] == "Sí"]
    return tabla


def csv_exportar_resultados(pred: pd.DataFrame) -> pd.DataFrame:
    """Tabla limpia y compatible para descarga CSV (icustay, Probabilidad, Nivel de riesgo, Alerta)."""
    orden = _orden_posiciones_por_riesgo(pred)
    pred_ord = pred.iloc[orden]
    return pd.DataFrame({
        "icustay": [str(idx) for idx in pred_ord.index],
        "Probabilidad": np.round(pred_ord["probabilidad"].to_numpy(dtype=float), 4),
        "Nivel de riesgo": pred_ord["nivel_riesgo"].astype(str).to_numpy(),
        "Alerta": np.where(pred_ord["alerta"].to_numpy(dtype=bool), "Sí", "No"),
    })


def resumen_lote_resultados(pred: pd.DataFrame, meta: pd.DataFrame | None = None) -> dict[str, object]:
    """Conteos agregados del lote evaluado para tarjetas y subtítulos."""
    conteo = pred["nivel_riesgo"].value_counts()
    por_nivel = {n: int(conteo.get(n, 0)) for n in NIVELES}
    es_medio = pred["nivel_riesgo"].eq("Medio")
    es_alerta = pred["alerta"].astype(bool)

    con_observaciones = 0
    pocos_registros = 0
    sin_evolucion = 0
    if meta is not None and len(meta) == len(pred):
        con_observaciones = sum(1 for i in range(len(meta)) if observaciones_paciente(meta.iloc[i]))
        pocos_registros = int((meta["n_registros"] < MIN_PUNTOS).sum())
        sin_evolucion = int((meta["n_registros"] < MIN_REGISTROS_EVOLUCION).sum())

    return {
        "total": len(pred),
        "por_nivel": por_nivel,
        "con_alerta": int(es_alerta.sum()),
        "medio_sin_alerta": int((es_medio & ~es_alerta).sum()),
        "medio_con_alerta": int((es_medio & es_alerta).sum()),
        "con_observaciones": con_observaciones,
        "pocos_registros": pocos_registros,
        "sin_evolucion": sin_evolucion,
    }


def resumen_contexto_paciente(
    fila_x: pd.Series,
    fila_pred: pd.Series,
    fila_meta: pd.Series | None = None,
) -> ContextoPaciente:
    """Extrae contexto de cobertura, calidad y avisos clínicos individuales para un paciente."""
    p = float(fila_pred["probabilidad"])
    nivel = str(fila_pred["nivel_riesgo"])
    alerta = bool(fila_pred["alerta"])

    edad_modelo = None if pd.isna(fila_x.get("age", np.nan)) else float(fila_x["age"])

    if fila_meta is not None:
        n_registros = int(fila_meta["n_registros"])
        hora_min = float(fila_meta["hora_min"])
        hora_max = float(fila_meta["hora_max"])
        edad_original = float(fila_meta["edad_original"])
        edad_truncada = bool(fila_meta["edad_truncada"])
        edad_menor_15 = bool(fila_meta["edad_menor_15"])
        variables_medidas = int(fila_meta["variables_medidas"])
        sin_complejidad = bool(fila_meta["sin_complejidad"])
        sin_glasgow = bool(fila_meta["sin_glasgow"])
        sin_ult12 = bool(fila_meta["sin_ult12"])
        sin_signos_vitales = bool(fila_meta["sin_signos_vitales"])
        n_presion_invertida = int(fila_meta["n_presion_invertida"])
        n_fuera_rango = int(fila_meta["n_fuera_rango"])
        n_descartadas_fisiologicas = int(fila_meta["n_descartadas_fisiologicas"])
        n_filas_fuera_48h = int(fila_meta["n_filas_fuera_48h"])
    else:
        n_log = fila_x.get("n_registros_log", np.nan)
        n_registros = None if pd.isna(n_log) else max(0, int(round(float(np.expm1(n_log)))))
        hora_min = None
        hora_max = None
        edad_original = edad_modelo
        edad_truncada = False
        edad_menor_15 = bool(edad_modelo is not None and edad_modelo < EDAD_MIN_ADULTO)
        variables_medidas = None
        sin_complejidad = bool(n_registros is not None and n_registros < MIN_PUNTOS)
        sin_glasgow = bool(pd.isna(fila_x.get("gcs_ultimo", np.nan)) or fila_x.get("falta_gcs", 0) == 1)
        sin_signos_vitales = bool(fila_x.get("falta_signos_vitales", 0) == 1)
        sin_ult12 = bool(fila_x.get("falta_ult12", 0) == 1 and not sin_signos_vitales)
        n_presion_invertida = 0
        n_fuera_rango = 0
        n_descartadas_fisiologicas = 0
        n_filas_fuera_48h = 0

    disponibles_detalle = sum(1 for var in VARIABLES_DETALLE if not pd.isna(fila_x.get(var, np.nan)))
    total_detalle = len(VARIABLES_DETALLE)
    falta_fc_ult12 = bool(fila_x.get("falta_ult12", 0) == 1)

    avisos: list[AvisoClinico] = []
    if sin_glasgow:
        avisos.append(AvisoClinico(
            nivel="warning",
            codigo="sin_glasgow",
            texto=(
                "Este paciente no tiene escala de Glasgow registrada. Sin esta variable la capacidad de detección "
                "del modelo cae casi a la mitad (AUPRC de 0,329 frente a 0,596 con Glasgow)."
            ),
        ))
    if sin_signos_vitales:
        avisos.append(AvisoClinico(
            nivel="warning",
            codigo="sin_signos_vitales",
            texto=(
                "No hay mediciones válidas de frecuencia cardíaca en las primeras 48 horas, lo que limita la "
                "información hemodinámica disponible para la estimación."
            ),
        ))
    if sin_ult12:
        avisos.append(AvisoClinico(
            nivel="warning",
            codigo="sin_ult12",
            texto=(
                "No hay mediciones registradas en las últimas 12 horas (después de la hora 36). Las variables de "
                "esa ventana quedan sin dato."
            ),
        ))
    elif falta_fc_ult12 and not sin_signos_vitales:
        avisos.append(AvisoClinico(
            nivel="info",
            codigo="sin_fc_ult12",
            texto=(
                "Hay registros después de la hora 36, pero falta frecuencia cardíaca en las últimas 12 horas; "
                "sus métricas de ventana final quedan sin dato."
            ),
        ))
    if sin_complejidad and n_registros is not None:
        avisos.append(AvisoClinico(
            nivel="warning",
            codigo="sin_complejidad",
            texto=texto_pocos_registros(n_registros),
        ))
    if edad_truncada and edad_original is not None:
        avisos.append(AvisoClinico(
            nivel="info",
            codigo="edad_truncada",
            texto=(
                f"La edad registrada fue {_formato_valor_compacto(edad_original)} años y se truncó a "
                f"{int(EDAD_MAX_ENTRENAMIENTO)} años para el modelo, igual que en los datos de entrenamiento "
                "(anonimización de MIMIC-III)."
            ),
        ))
    if edad_menor_15 and edad_original is not None:
        avisos.append(AvisoClinico(
            nivel="warning",
            codigo="edad_menor_15",
            texto=(
                f"La edad registrada es {_formato_valor_compacto(edad_original)} años (menor a "
                f"{int(EDAD_MIN_ADULTO)}). El modelo se entrenó solo con pacientes adultos de UCI."
            ),
        ))
    if n_descartadas_fisiologicas > 0:
        partes: list[str] = []
        if n_presion_invertida > 0:
            partes.append(f"{n_presion_invertida} registro(s) con presión sistólica menor que la diastólica")
        if n_fuera_rango > 0:
            partes.append(f"{n_fuera_rango} medición(es) fuera de los rangos fisiológicos del entrenamiento")
        avisos.append(AvisoClinico(
            nivel="info",
            codigo="limpieza_fisiologica",
            texto="Se descartaron " + " y ".join(partes) + " en este paciente (quedan como no medidas).",
        ))
    if n_filas_fuera_48h > 0:
        avisos.append(AvisoClinico(
            nivel="info",
            codigo="filas_fuera_48h",
            texto=f"Se excluyeron {n_filas_fuera_48h} fila(s) fuera del intervalo de 0 a 48 horas en este paciente.",
        ))
    if disponibles_detalle < UMBRAL_DATOS_INCOMPLETOS:
        avisos.append(AvisoClinico(
            nivel="warning",
            codigo="datos_muy_incompletos",
            texto=(
                f"Datos muy incompletos: solo hay información disponible en {disponibles_detalle} de las "
                f"{total_detalle} variables clave mostradas abajo. Interprete la probabilidad con mayor cautela."
            ),
        ))

    return ContextoPaciente(
        n_registros=n_registros,
        hora_min=hora_min,
        hora_max=hora_max,
        cobertura_horas=formato_rango_horas(hora_min, hora_max),
        edad_modelo=edad_modelo,
        edad_original=edad_original,
        edad_truncada=edad_truncada,
        edad_menor_15=edad_menor_15,
        variables_medidas=variables_medidas,
        total_variables_clinicas=len(MEDICIONES),
        variables_detalle_disponibles=disponibles_detalle,
        total_variables_detalle=total_detalle,
        sin_complejidad=sin_complejidad,
        sin_glasgow=sin_glasgow,
        sin_ult12=sin_ult12,
        sin_signos_vitales=sin_signos_vitales,
        n_presion_invertida=n_presion_invertida,
        n_fuera_rango=n_fuera_rango,
        n_descartadas_fisiologicas=n_descartadas_fisiologicas,
        n_filas_fuera_48h=n_filas_fuera_48h,
        zona_riesgo_texto=describir_zona_riesgo(p, nivel, alerta),
        avisos=tuple(avisos),
    )


def tabla_variables_detalle(
    fila_x: pd.Series,
    contexto: ContextoPaciente | None = None,
) -> pd.DataFrame:
    """Construye la tabla de variables clave del paciente con formato en español y estado clínico."""
    filas = []
    for var, (desc, rango, unidad) in VARIABLES_DETALLE.items():
        v = fila_x.get(var, np.nan)
        if var == "age" and not pd.isna(v):
            valor_base = f"{formato_numero_es(float(v), 1)} {unidad}".strip()
            if contexto is not None and contexto.edad_truncada and contexto.edad_original is not None:
                valor = f"{valor_base} (orig. {_formato_valor_compacto(contexto.edad_original)})"
                referencia = f"≤ {int(EDAD_MAX_ENTRENAMIENTO)} {unidad}".strip()
                estado = "Truncada a 90"
            elif contexto is not None and contexto.edad_menor_15:
                valor = valor_base
                referencia = f"≥ {int(EDAD_MIN_ADULTO)} {unidad}".strip()
                estado = "Menor de 15 años"
            else:
                valor = valor_base
                referencia = "—"
                estado = "—"
        elif pd.isna(v):
            valor = "—"
            referencia = "—" if rango is None else f"{rango[0]} – {rango[1]} {unidad}".strip().replace(".", ",")
            estado = "Sin dato"
        else:
            decimales = 2 if var in ("shock_index_ult12_max", "ph_min") else (0 if var == "gcs_ultimo" else 1)
            valor = formato_numero_es(float(v), decimales) + (f" {unidad}" if unidad else "")
            referencia = "—" if rango is None else f"{rango[0]} – {rango[1]} {unidad}".strip().replace(".", ",")
            estado = (
                "—"
                if rango is None
                else ("Dentro del rango" if rango[0] <= float(v) <= rango[1] else "Fuera del rango")
            )
        filas.append({
            "Variable": desc,
            "Valor": valor,
            "Referencia": referencia,
            "Estado": estado,
        })
    return pd.DataFrame(filas)
