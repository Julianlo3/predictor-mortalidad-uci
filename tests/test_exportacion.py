"""Pruebas de Fase 4: exportación clínica en CSV (resumen, lote detallado e informe individual)."""
import io
from pathlib import Path

import pandas as pd
import pytest

from src.explicabilidad import crear_explicador, explicar_paciente
from src.exportacion import (
    csv_detalle_paciente,
    csv_detallado_lote,
    csv_resumen_lote,
    sanitizar_nombre_archivo,
    serializar_csv_excel,
)
from src.modelo import cargar_modelo, columnas_del_modelo, predecir
from src.series import procesar_series

RAIZ = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def modelo():
    return cargar_modelo()


@pytest.fixture(scope="module")
def explicador(modelo):
    return crear_explicador(modelo)


@pytest.fixture(scope="module")
def lote_ejemplo(modelo):
    df = pd.read_csv(RAIZ / "data" / "ejemplo_series_sinteticas.csv")
    r = procesar_series(df, columnas_del_modelo(modelo))
    assert r.valido, r.errores
    pred = predecir(modelo, r.variables)
    return r.variables, r.metadatos, pred


def test_sanitizar_nombre_archivo():
    assert sanitizar_nombre_archivo("SINT-03 (ejemplo)") == "SINT-03_ejemplo"
    assert sanitizar_nombre_archivo("PAC / 01: crítico") == "PAC_01_critico"
    assert sanitizar_nombre_archivo("   ") == "paciente"
    assert len(sanitizar_nombre_archivo("A" * 100)) == 60


def test_serializar_csv_excel_incluye_bom_y_conserva_tildes():
    df = pd.DataFrame([{"icustay": "PAC-01", "Alerta": "Sí", "Nota": "SpO₂ y pH sanguíneo"}])
    crudo = serializar_csv_excel(df)
    assert crudo.startswith(b"\xef\xbb\xbf")
    leido = pd.read_csv(io.BytesIO(crudo), encoding="utf-8-sig")
    assert leido.loc[0, "Alerta"] == "Sí"
    assert "SpO₂" in leido.loc[0, "Nota"]


def test_csv_resumen_y_detallado_lote(lote_ejemplo):
    X, meta, pred = lote_ejemplo

    resumen = csv_resumen_lote(pred)
    assert list(resumen.columns) == ["icustay", "Probabilidad", "Nivel de riesgo", "Alerta"]
    assert len(resumen) == 12
    assert resumen["Probabilidad"].is_monotonic_decreasing

    detallado = csv_detallado_lote(pred, meta=meta, X=X)
    assert len(detallado) == 12
    assert detallado["Probabilidad"].is_monotonic_decreasing
    for col in (
        "icustay", "Probabilidad", "Nivel de riesgo", "Alerta", "Tramo_riesgo",
        "Registros_48h", "Ventana_horas", "Edad_original", "Edad_modelo",
        "Sin_Glasgow", "Observaciones", "Ultimo_Glasgow", "Indice_shock_ult12_max",
    ):
        assert col in detallado.columns
    fila_s3 = detallado[detallado["icustay"] == "SINT-03"].iloc[0]
    assert fila_s3["Sin_Glasgow"] == "Sí"
    assert pd.isna(fila_s3["Ultimo_Glasgow"])


def test_csv_detalle_paciente_completo_y_sin_glasgow(modelo, explicador, lote_ejemplo):
    X, meta, pred = lote_ejemplo

    exp6 = explicar_paciente(modelo, X.loc["SINT-06"], explicador=explicador)
    df6 = csv_detalle_paciente(
        "SINT-06", X.loc["SINT-06"], pred.loc["SINT-06"], meta.loc["SINT-06"], explicacion=exp6, origen="ejemplo"
    )
    assert list(df6.columns) == ["Seccion", "Concepto", "Valor", "Referencia", "Estado_o_detalle"]
    secciones = set(df6["Seccion"])
    assert {
        "Resumen",
        "Contexto_datos",
        "Explicabilidad_SHAP_grupos",
        "Explicabilidad_SHAP_variables",
        "Referencia_clinica_UCI",
    } <= secciones
    # Verificar ida y vuelta de serialización UTF-8 BOM
    leido = pd.read_csv(io.BytesIO(serializar_csv_excel(df6)), encoding="utf-8-sig")
    assert len(leido) == len(df6)

    # Paciente sin Glasgow (SINT-03) y también caso muy incompleto sin meta ni explicación
    exp3 = explicar_paciente(modelo, X.loc["SINT-03"], explicador=explicador)
    df3 = csv_detalle_paciente("SINT-03", X.loc["SINT-03"], pred.loc["SINT-03"], meta.loc["SINT-03"], explicacion=exp3)
    assert any("sin_glasgow" in c for c in df3["Concepto"])

    df_min = csv_detalle_paciente("SINT-03", X.loc["SINT-03"], pred.loc["SINT-03"], fila_meta=None, explicacion=None)
    assert "Explicabilidad_SHAP_grupos" not in set(df_min["Seccion"])
    assert "Resumen" in set(df_min["Seccion"]) and "Referencia_clinica_UCI" in set(df_min["Seccion"])
