"""Explicabilidad individual (Parte A: SHAP exacto) y comparación clínica frente a rangos UCI (Parte B).

Módulo puro independiente de Streamlit:
- Desenvuelve el HistGradientBoostingClassifier interno del CalibratedClassifierCV calibrado (sigmoide).
- Calcula contribuciones locales exactas con shap.TreeExplainer (valor_base + suma(SHAP) == decision_function).
- Traduce las 158 variables internas a etiquetas clínicas legibles en español y 13 grupos fisiológicos aditivos.
- Calcula la posición normalizada de las variables clave del paciente respecto a rangos fisiológicos UCI.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.detalle import formato_numero_es
from src.modelo import columnas_del_modelo
from src.referencias import VARIABLES_DETALLE

# Información clínica de las 11 señales base usadas en el pipeline de Fase 3
_SENALES_INFO: dict[str, tuple[str, str, str, int]] = {
    # prefijo: (nombre_corto, grupo_clinico, unidad, decimales)
    "gcs": ("Glasgow", "Escala de Glasgow", "pts", 1),
    "resp_rate": ("Frec. respiratoria", "Frecuencia respiratoria", "rpm", 1),
    "temperature": ("Temperatura", "Temperatura corporal", "°C", 1),
    "spo2": ("SpO₂", "Oxigenación (SpO₂)", "%", 1),
    "shock_index": ("Índice de shock", "Índice de shock (FC/PAS)", "", 2),
    "heart_rate": ("Frec. cardíaca", "Frecuencia cardíaca", "lpm", 1),
    "systolic_bp": ("Presión sistólica", "Presión arterial", "mmHg", 1),
    "diastolic_bp": ("Presión diastólica", "Presión arterial", "mmHg", 1),
    "mean_bp": ("Presión media", "Presión arterial", "mmHg", 1),
    "glucose": ("Glucosa", "Glucosa", "mg/dL", 1),
    "ph": ("pH sanguíneo", "Equilibrio ácido-base (pH)", "", 2),
}

_SUFIJOS_ESTADISTICOS: dict[str, str] = {
    "mean": "promedio 48 h",
    "min": "mínimo 48 h",
    "max": "máximo 48 h",
    "std": "variabilidad (DE)",
    "ult12_mean": "prom. últ. 12 h",
    "ult12_min": "mín. últ. 12 h",
    "ult12_max": "máx. últ. 12 h",
    "cambio": "cambio 0–12 vs 36–48 h",
}

_SUFIJOS_COMPLEJIDAD: dict[str, str] = {
    "perm_ent": "entropía de permutación",
    "spec_ent": "entropía espectral",
    "svd_ent": "entropía SVD",
    "hjorth_mob": "movilidad de Hjorth",
    "hjorth_comp": "complejidad de Hjorth",
    "zerocross": "cruces por cero",
    "petrosian_fd": "dim. fractal Petrosian",
    "katz_fd": "dim. fractal Katz",
    "higuchi_fd": "dim. fractal Higuchi",
    "dfa": "análisis DFA",
}

_VARIABLES_ESPECIALES: dict[str, tuple[str, str, str, int]] = {
    "age": ("Edad", "Edad", "años", 1),
    "gender_2": ("Género (código 2)", "Demografía (género y peso)", "", 0),
    "weight": ("Peso", "Demografía (género y peso)", "kg", 1),
    "gcs_ultimo": ("Último Glasgow registrado", "Escala de Glasgow", "pts", 0),
    "n_registros_log": ("Cantidad de registros en 48 h", "Cobertura y datos faltantes", "reg.", 0),
    "falta_ph": ("Sin dato de pH", "Cobertura y datos faltantes", "", 0),
    "falta_gcs": ("Sin dato de Glasgow", "Cobertura y datos faltantes", "", 0),
    "falta_peso": ("Sin dato de peso", "Cobertura y datos faltantes", "", 0),
    "falta_temperatura": ("Sin dato de temperatura", "Cobertura y datos faltantes", "", 0),
    "falta_glucosa": ("Sin dato de glucosa", "Cobertura y datos faltantes", "", 0),
    "falta_signos_vitales": ("Sin signos vitales (FC)", "Cobertura y datos faltantes", "", 0),
    "falta_ult12": ("Sin FC en últimas 12 h", "Cobertura y datos faltantes", "", 0),
}

GRUPO_COMPLEJIDAD = "Complejidad temporal (antropy)"
LIMITE_NORMA_VISUAL = (-0.85, 1.85)  # recorte visual del eje normalizado [0, 1] para evitar compresión por extremos


@dataclass(frozen=True)
class InfoVariable:
    variable: str
    etiqueta: str
    grupo: str
    unidad: str
    decimales: int
    es_binaria: bool = False
    es_conteo_log: bool = False


@dataclass(frozen=True)
class ExplicacionPaciente:
    valor_base_log_odds: float
    puntaje_log_odds: float
    probabilidad_base_calibrada: float
    probabilidad_calibrada: float
    pendiente_calibracion: float | None
    error_aditividad: float
    por_variable: pd.DataFrame
    por_grupo: pd.DataFrame
    top_aumentan: pd.DataFrame
    top_reducen: pd.DataFrame


def describir_variable(nombre: str) -> InfoVariable:
    """Traduce cualquiera de las 158 variables internas del modelo a etiqueta y grupo clínico en español."""
    if nombre in _VARIABLES_ESPECIALES:
        etiqueta, grupo, unidad, dec = _VARIABLES_ESPECIALES[nombre]
        return InfoVariable(
            variable=nombre,
            etiqueta=etiqueta,
            grupo=grupo,
            unidad=unidad,
            decimales=dec,
            es_binaria=(nombre == "gender_2" or nombre.startswith("falta_")),
            es_conteo_log=(nombre == "n_registros_log"),
        )

    for prefijo, (nom_senal, grupo_senal, unidad, dec) in _SENALES_INFO.items():
        marca = f"{prefijo}_"
        if not nombre.startswith(marca):
            continue
        sufijo = nombre[len(marca):]
        if sufijo in _SUFIJOS_ESTADISTICOS:
            return InfoVariable(
                variable=nombre,
                etiqueta=f"{nom_senal} ({_SUFIJOS_ESTADISTICOS[sufijo]})",
                grupo=grupo_senal,
                unidad=unidad,
                decimales=dec,
            )
        if sufijo in _SUFIJOS_COMPLEJIDAD:
            return InfoVariable(
                variable=nombre,
                etiqueta=f"{nom_senal} ({_SUFIJOS_COMPLEJIDAD[sufijo]})",
                grupo=GRUPO_COMPLEJIDAD,
                unidad="",
                decimales=3,
            )

    raise KeyError(f"Variable desconocida del modelo sin traducción clínica: {nombre}")


def formatear_valor_variable(nombre: str, valor) -> str:
    """Formatea el valor numérico de una variable del modelo en formato clínico legible."""
    if valor is None or pd.isna(valor):
        return "Sin dato"
    info = describir_variable(nombre)
    v = float(valor)
    if nombre == "gender_2":
        return "Código 2" if int(round(v)) == 1 else "Código 1"
    if info.es_binaria:
        return "Sí (faltante)" if int(round(v)) == 1 else "No (medido)"
    if info.es_conteo_log:
        n_reg = max(0, int(round(float(np.expm1(v)))))
        return f"{n_reg} reg."
    texto = formato_numero_es(v, info.decimales)
    return f"{texto} {info.unidad}".strip()


def extraer_estimador_interno(modelo):
    """Extrae el HistGradientBoostingClassifier interno y su calibrador sigmoide (si existe)."""
    calibrados = getattr(modelo, "calibrated_classifiers_", None)
    if calibrados:
        cc = calibrados[0]
        estimador = getattr(cc.estimator, "estimator", cc.estimator)
        calibrador = cc.calibrators[0] if getattr(cc, "calibrators", None) else None
        return estimador, calibrador
    return getattr(modelo, "estimator", modelo), None


def _aplicar_calibrador(calibrador, log_odds: float) -> float:
    if calibrador is not None:
        return float(np.asarray(calibrador.predict(np.array([log_odds], dtype=float))).ravel()[0])
    return float(1.0 / (1.0 + np.exp(-log_odds)))


def crear_explicador(modelo):
    """Construye shap.TreeExplainer sobre el HistGradientBoostingClassifier interno."""
    import shap

    estimador, _ = extraer_estimador_interno(modelo)
    return shap.TreeExplainer(estimador)


def explicar_paciente(
    modelo,
    fila_x: pd.Series,
    explicador=None,
    top_n: int = 8,
) -> ExplicacionPaciente:
    """Calcula la explicabilidad SHAP local exacta para un paciente y su resumen por señal clínica."""
    columnas = columnas_del_modelo(modelo)
    X_uno = pd.DataFrame([[fila_x.get(c, np.nan) for c in columnas]], columns=columnas, dtype=float)

    estimador, calibrador = extraer_estimador_interno(modelo)
    if explicador is None:
        explicador = crear_explicador(modelo)

    valores_shap = np.asarray(explicador.shap_values(X_uno), dtype=float)
    if valores_shap.ndim == 2:
        shap_vec = valores_shap[0]
    elif valores_shap.ndim == 3:
        shap_vec = valores_shap[0, :, -1]
    else:
        shap_vec = valores_shap.ravel()

    ev_arr = np.asarray(explicador.expected_value, dtype=float).ravel()
    valor_base = float(ev_arr[-1])
    puntaje_real = float(np.asarray(estimador.decision_function(X_uno), dtype=float).ravel()[0])
    error_aditividad = abs((valor_base + float(shap_vec.sum())) - puntaje_real)

    prob_base = _aplicar_calibrador(calibrador, valor_base)
    prob_cal = float(modelo.predict_proba(X_uno)[0, 1])
    pendiente = float(calibrador.a_) if (calibrador is not None and hasattr(calibrador, "a_")) else None

    filas_var = []
    for col, s in zip(columnas, shap_vec):
        info = describir_variable(col)
        val = X_uno.iloc[0][col]
        s_f = float(s)
        direccion = "Aumenta riesgo" if s_f > 0 else ("Reduce riesgo" if s_f < 0 else "Neutro")
        filas_var.append({
            "variable": col,
            "etiqueta": info.etiqueta,
            "grupo": info.grupo,
            "valor": np.nan if pd.isna(val) else float(val),
            "valor_texto": formatear_valor_variable(col, val),
            "shap": s_f,
            "abs_shap": abs(s_f),
            "direccion": direccion,
        })

    por_variable = (
        pd.DataFrame(filas_var)
        .sort_values(["abs_shap", "variable"], ascending=[False, True], kind="mergesort")
        .reset_index(drop=True)
    )

    filas_grupo = []
    for grupo, sub in por_variable.groupby("grupo", sort=False):
        s_total = float(sub["shap"].sum())
        principal = sub.iloc[0]
        direccion = "Aumenta riesgo" if s_total > 0 else ("Reduce riesgo" if s_total < 0 else "Neutro")
        filas_grupo.append({
            "grupo": grupo,
            "shap": s_total,
            "abs_shap": abs(s_total),
            "n_variables": len(sub),
            "principal_variable": str(principal["etiqueta"]),
            "principal_valor": str(principal["valor_texto"]),
            "direccion": direccion,
        })

    por_grupo = (
        pd.DataFrame(filas_grupo)
        .sort_values(["abs_shap", "grupo"], ascending=[False, True], kind="mergesort")
        .reset_index(drop=True)
    )

    top_aumentan = (
        por_variable[por_variable["shap"] > 0]
        .sort_values(["shap", "variable"], ascending=[False, True], kind="mergesort")
        .head(top_n)
        .reset_index(drop=True)
    )
    top_reducen = (
        por_variable[por_variable["shap"] < 0]
        .sort_values(["shap", "variable"], ascending=[True, True], kind="mergesort")
        .head(top_n)
        .reset_index(drop=True)
    )

    return ExplicacionPaciente(
        valor_base_log_odds=valor_base,
        puntaje_log_odds=puntaje_real,
        probabilidad_base_calibrada=prob_base,
        probabilidad_calibrada=prob_cal,
        pendiente_calibracion=pendiente,
        error_aditividad=error_aditividad,
        por_variable=por_variable,
        por_grupo=por_grupo,
        top_aumentan=top_aumentan,
        top_reducen=top_reducen,
    )


def comparar_rangos_clinicos(fila_x: pd.Series) -> pd.DataFrame:
    """Parte B: posición normalizada de las variables clave del paciente frente a rangos fisiológicos UCI.

    El rango normal [min_ref, max_ref] se proyecta en [0, 1]:
    - < 0: por debajo del rango normal
    - 0 a 1: dentro del rango normal
    - > 1: por encima del rango normal
    """
    lo_vis, hi_vis = LIMITE_NORMA_VISUAL
    filas = []
    for var, (desc, rango, unidad) in VARIABLES_DETALLE.items():
        if rango is None:
            continue
        v = fila_x.get(var, np.nan)
        if pd.isna(v):
            continue
        v_f = float(v)
        lo, hi = float(rango[0]), float(rango[1])
        amplitud = hi - lo
        pos_norm = (v_f - lo) / amplitud if amplitud > 0 else 0.5
        pos_visual = float(np.clip(pos_norm, lo_vis, hi_vis))
        recortado = pos_norm < lo_vis or pos_norm > hi_vis

        decimales = 2 if var in ("shock_index_ult12_max", "ph_min") else (0 if var == "gcs_ultimo" else 1)
        valor_texto = formato_numero_es(v_f, decimales) + (f" {unidad}" if unidad else "")
        rango_texto = f"{rango[0]} – {rango[1]} {unidad}".strip().replace(".", ",")

        if v_f < lo:
            estado = "Por debajo del rango"
            delta_txt = formato_numero_es(lo - v_f, decimales)
            desviacion = f"-{delta_txt} {unidad} bajo el mínimo".strip()
        elif v_f > hi:
            estado = "Por encima del rango"
            delta_txt = formato_numero_es(v_f - hi, decimales)
            desviacion = f"+{delta_txt} {unidad} sobre el máximo".strip()
        else:
            estado = "Dentro del rango"
            desviacion = "Dentro del rango de referencia"

        filas.append({
            "variable": var,
            "etiqueta": desc,
            "valor": v_f,
            "valor_texto": valor_texto,
            "rango_texto": rango_texto,
            "pos_norm": pos_norm,
            "pos_visual": pos_visual,
            "recortado": recortado,
            "estado": estado,
            "desviacion": desviacion,
        })

    return pd.DataFrame(filas)
