"""Exportación clínica en formato CSV (lote resumido, lote detallado e informe individual).

Todas las salidas se serializan en UTF-8 con BOM (utf-8-sig) para abrir tildes, eñes y símbolos clínicos
correctamente en Excel/LibreOffice sin perder compatibilidad con herramientas estándar de análisis.
"""
import re
import unicodedata

import numpy as np
import pandas as pd

from src.detalle import (
    csv_exportar_resultados,
    describir_zona_riesgo,
    formato_numero_es,
    formato_porcentaje,
    formato_rango_horas,
    observaciones_paciente,
    resumen_contexto_paciente,
    tabla_variables_detalle,
)
from src.explicabilidad import ExplicacionPaciente
from src.modelo import UMBRAL_ALERTA
from src.referencias import AVISO

_COLUMNAS_CLINICAS_LOTE: tuple[tuple[str, str, int], ...] = (
    ("gcs_ultimo", "Ultimo_Glasgow", 0),
    ("resp_rate_mean", "FR_media_rpm", 1),
    ("temperature_mean", "Temperatura_media_C", 1),
    ("shock_index_ult12_max", "Indice_shock_ult12_max", 2),
    ("spo2_ult12_mean", "SpO2_ult12_media_pct", 1),
    ("systolic_bp_ult12_min", "PAS_ult12_min_mmHg", 1),
    ("heart_rate_ult12_min", "FC_ult12_min_lpm", 1),
    ("ph_min", "pH_min", 2),
)


def sanitizar_nombre_archivo(texto: str, predeterminado: str = "paciente") -> str:
    """Convierte un identificador libre (icustay) en un fragmento seguro para nombres de archivo CSV."""
    normalizado = unicodedata.normalize("NFKD", str(texto or "")).encode("ascii", "ignore").decode("ascii")
    limpio = re.sub(r"[^A-Za-z0-9._-]+", "_", normalizado)
    limpio = re.sub(r"_+", "_", limpio).strip("_.-")
    return limpio[:60] if limpio else predeterminado


def serializar_csv_excel(df: pd.DataFrame) -> bytes:
    """Serializa un DataFrame a CSV UTF-8 con BOM para compatibilidad directa con Excel y pandas."""
    return df.to_csv(index=False).encode("utf-8-sig")


def csv_resumen_lote(pred: pd.DataFrame) -> pd.DataFrame:
    """CSV limpio compatible de 4 columnas (icustay, Probabilidad, Nivel de riesgo, Alerta)."""
    return csv_exportar_resultados(pred)


def csv_detallado_lote(
    pred: pd.DataFrame,
    meta: pd.DataFrame | None = None,
    X: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """CSV ampliado del lote con trazabilidad por paciente y variables clínicas clave."""
    claves = pd.DataFrame({
        "_pos": np.arange(len(pred), dtype=int),
        "_prob": pred["probabilidad"].to_numpy(dtype=float),
        "_id": [str(idx) for idx in pred.index],
    })
    orden = claves.sort_values(by=["_prob", "_id"], ascending=[False, True], kind="mergesort")["_pos"].tolist()
    pred_ord = pred.iloc[orden]

    datos: dict[str, object] = {
        "icustay": [str(idx) for idx in pred_ord.index],
        "Probabilidad": np.round(pred_ord["probabilidad"].to_numpy(dtype=float), 4),
        "Nivel de riesgo": pred_ord["nivel_riesgo"].astype(str).to_numpy(),
        "Alerta": np.where(pred_ord["alerta"].to_numpy(dtype=bool), "Sí", "No"),
        "Tramo_riesgo": [
            describir_zona_riesgo(
                float(pred_ord.iloc[i]["probabilidad"]),
                str(pred_ord.iloc[i]["nivel_riesgo"]),
                bool(pred_ord.iloc[i]["alerta"]),
            )
            for i in range(len(pred_ord))
        ],
    }

    if meta is not None and len(meta) == len(pred):
        meta_ord = meta.iloc[orden]
        datos["Registros_48h"] = meta_ord["n_registros"].to_numpy(dtype=int)
        datos["Ventana_horas"] = [
            formato_rango_horas(meta_ord.iloc[i]["hora_min"], meta_ord.iloc[i]["hora_max"])
            for i in range(len(meta_ord))
        ]
        datos["Edad_original"] = np.round(meta_ord["edad_original"].to_numpy(dtype=float), 1)
        datos["Edad_truncada_90"] = np.where(meta_ord["edad_truncada"].to_numpy(dtype=bool), "Sí", "No")
        datos["Sin_Glasgow"] = np.where(meta_ord["sin_glasgow"].to_numpy(dtype=bool), "Sí", "No")
        datos["Sin_ultimas_12h"] = np.where(meta_ord["sin_ult12"].to_numpy(dtype=bool), "Sí", "No")
        datos["Sin_complejidad_antropy"] = np.where(meta_ord["sin_complejidad"].to_numpy(dtype=bool), "Sí", "No")
        datos["Mediciones_descartadas"] = meta_ord["n_descartadas_fisiologicas"].to_numpy(dtype=int)
        datos["Observaciones"] = [
            " · ".join(tags) if (tags := observaciones_paciente(meta_ord.iloc[i])) else "—"
            for i in range(len(meta_ord))
        ]

    if X is not None and len(X) == len(pred):
        X_ord = X.iloc[orden]
        if "age" in X_ord.columns:
            datos["Edad_modelo"] = np.round(X_ord["age"].to_numpy(dtype=float), 1)
        for col_x, col_out, dec in _COLUMNAS_CLINICAS_LOTE:
            if col_x in X_ord.columns:
                datos[col_out] = np.round(X_ord[col_x].to_numpy(dtype=float), dec)

    return pd.DataFrame(datos)


def _formato_shap_csv(valor: float) -> str:
    signo = "+" if valor > 0 else ("-" if valor < 0 else "")
    return f"{signo}{formato_numero_es(abs(valor), 4)} log-odds"


def csv_detalle_paciente(
    id_paciente: str,
    fila_x: pd.Series,
    fila_pred: pd.Series,
    fila_meta: pd.Series | None = None,
    explicacion: ExplicacionPaciente | None = None,
    origen: str = "",
    max_vars_shap: int = 12,
) -> pd.DataFrame:
    """Construye un CSV tabular estructurado con resumen, contexto, SHAP y referencia UCI de un paciente."""
    p = float(fila_pred["probabilidad"])
    nivel = str(fila_pred["nivel_riesgo"])
    alerta = bool(fila_pred["alerta"])
    ctx = resumen_contexto_paciente(fila_x, fila_pred, fila_meta)

    filas: list[dict[str, str]] = [
        {"Seccion": "Resumen", "Concepto": "Identificador (icustay)", "Valor": str(id_paciente), "Referencia": "—", "Estado_o_detalle": "—"},
        {"Seccion": "Resumen", "Concepto": "Origen de los datos", "Valor": origen or "No especificado", "Referencia": "—", "Estado_o_detalle": "—"},
        {"Seccion": "Resumen", "Concepto": "Probabilidad estimada", "Valor": f"{p:.4f}", "Referencia": formato_porcentaje(p), "Estado_o_detalle": ctx.zona_riesgo_texto},
        {"Seccion": "Resumen", "Concepto": "Nivel de riesgo", "Valor": nivel, "Referencia": "Bajo <10 % · Medio 10-30 % · Alto >=30 %", "Estado_o_detalle": "—"},
        {"Seccion": "Resumen", "Concepto": "Alerta clínica", "Valor": "Sí" if alerta else "No", "Referencia": f"Umbral >= {formato_porcentaje(UMBRAL_ALERTA)}", "Estado_o_detalle": "—"},
        {"Seccion": "Resumen", "Concepto": "Aviso académico", "Valor": AVISO, "Referencia": "—", "Estado_o_detalle": "Uso exclusivamente académico"},
    ]

    filas.extend([
        {"Seccion": "Contexto_datos", "Concepto": "Registros válidos en 48 h", "Valor": "—" if ctx.n_registros is None else str(ctx.n_registros), "Referencia": ">= 20 para complejidad", "Estado_o_detalle": "Sin medidas antropy" if ctx.sin_complejidad else "Con medidas antropy"},
        {"Seccion": "Contexto_datos", "Concepto": "Ventana horaria cubierta", "Valor": ctx.cobertura_horas, "Referencia": "0 - 48 h", "Estado_o_detalle": "Sin datos >36 h" if ctx.sin_ult12 else "Incluye últimas 12 h"},
        {"Seccion": "Contexto_datos", "Concepto": "Variables clave con dato", "Valor": f"{ctx.variables_detalle_disponibles}/{ctx.total_variables_detalle}", "Referencia": "11 variables principales", "Estado_o_detalle": "—"},
    ])
    for aviso in ctx.avisos:
        filas.append({
            "Seccion": "Contexto_datos",
            "Concepto": f"Aviso ({aviso.codigo})",
            "Valor": aviso.texto,
            "Referencia": aviso.nivel,
            "Estado_o_detalle": "—",
        })

    if explicacion is not None:
        filas.append({
            "Seccion": "Explicabilidad_SHAP_grupos",
            "Concepto": "Referencia base del modelo",
            "Valor": f"{explicacion.probabilidad_base_calibrada:.4f}",
            "Referencia": f"Base {formato_numero_es(explicacion.valor_base_log_odds, 4)} log-odds",
            "Estado_o_detalle": "Escala interna antes de calibración sigmoide (monótona creciente)",
        })
        grupos_activos = explicacion.por_grupo[explicacion.por_grupo["abs_shap"] > 1e-6]
        for _, r in grupos_activos.iterrows():
            filas.append({
                "Seccion": "Explicabilidad_SHAP_grupos",
                "Concepto": str(r["grupo"]),
                "Valor": _formato_shap_csv(float(r["shap"])),
                "Referencia": f"Principal: {r['principal_variable']} = {r['principal_valor']}",
                "Estado_o_detalle": f"{r['direccion']} ({int(r['n_variables'])} var.)",
            })

        vars_activas = explicacion.por_variable[explicacion.por_variable["abs_shap"] > 1e-6].head(max_vars_shap)
        for _, r in vars_activas.iterrows():
            filas.append({
                "Seccion": "Explicabilidad_SHAP_variables",
                "Concepto": str(r["etiqueta"]),
                "Valor": str(r["valor_texto"]),
                "Referencia": _formato_shap_csv(float(r["shap"])),
                "Estado_o_detalle": f"{r['direccion']} · {r['grupo']}",
            })

    tabla_uci = tabla_variables_detalle(fila_x, ctx)
    for _, r in tabla_uci.iterrows():
        filas.append({
            "Seccion": "Referencia_clinica_UCI",
            "Concepto": str(r["Variable"]),
            "Valor": str(r["Valor"]),
            "Referencia": str(r["Referencia"]),
            "Estado_o_detalle": str(r["Estado"]),
        })

    return pd.DataFrame(filas, columns=["Seccion", "Concepto", "Valor", "Referencia", "Estado_o_detalle"])
