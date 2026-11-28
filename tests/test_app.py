"""Pruebas del modelo, umbrales de la Fase 4, plantilla CSV y regresión numérica.

Ejecutar desde la raíz del repositorio:  python -m pytest -v
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.modelo import (
    UMBRAL_ALERTA,
    cargar_modelo,
    columnas_del_modelo,
    nivel_de_riesgo,
    predecir,
    verificar_matriz_modelo,
)
from src.series import ORDEN_PLANTILLA, procesar_series

RAIZ = Path(__file__).resolve().parents[1]

# Probabilidades de referencia verificadas con el pipeline de la Fase 3 V6 sobre ejemplo_series_sinteticas.csv
PROBABILIDADES_REFERENCIA = {
    "SINT-01": 0.017224,
    "SINT-02": 0.135237,
    "SINT-03": 0.612467,
    "SINT-04": 0.015916,
    "SINT-05": 0.119978,
    "SINT-06": 0.755648,
    "SINT-07": 0.018303,
    "SINT-08": 0.097972,
    "SINT-09": 0.738898,
    "SINT-10": 0.017346,
    "SINT-11": 0.127456,
    "SINT-12": 0.743594,
}


@pytest.fixture(scope="module")
def modelo():
    return cargar_modelo()


@pytest.fixture(scope="module")
def series_ejemplo():
    return pd.read_csv(RAIZ / "data" / "ejemplo_series_sinteticas.csv")


def test_modelo_espera_158_variables(modelo):
    assert len(columnas_del_modelo(modelo)) == 158


def test_plantilla_series_tiene_columnas_originales():
    plantilla = pd.read_csv(RAIZ / "data" / "plantilla_series_horarias.csv")
    assert len(plantilla.columns) == 18
    assert list(plantilla.columns) == ORDEN_PLANTILLA


def test_niveles_de_riesgo_usan_los_cortes_de_la_fase_4():
    p = np.array([0.0, 0.0999, 0.10, 0.2999, 0.30, 1.0])
    assert list(nivel_de_riesgo(p)) == ["Bajo", "Bajo", "Medio", "Medio", "Alto", "Alto"]
    assert UMBRAL_ALERTA == 0.142


def test_regresion_probabilidades_ejemplos_sinteticos(modelo, series_ejemplo):
    r = procesar_series(series_ejemplo, columnas_del_modelo(modelo))
    assert r.valido, r.errores
    pred = predecir(modelo, r.variables)
    assert pred["probabilidad"].between(0, 1).all()
    assert set(pred["nivel_riesgo"]) <= {"Bajo", "Medio", "Alto"}
    assert (pred["alerta"] == (pred["probabilidad"] >= UMBRAL_ALERTA)).all()
    for id_pac, esperado in PROBABILIDADES_REFERENCIA.items():
        assert np.isclose(pred.loc[id_pac, "probabilidad"], esperado, atol=1e-5), id_pac


def test_orden_de_columnas_csv_no_cambia_la_prediccion(modelo, series_ejemplo):
    columnas = columnas_del_modelo(modelo)
    invertido = series_ejemplo[list(series_ejemplo.columns[::-1])]
    a = predecir(modelo, procesar_series(series_ejemplo, columnas).variables)["probabilidad"]
    b = predecir(modelo, procesar_series(invertido, columnas).variables)["probabilidad"]
    assert np.allclose(a.to_numpy(), b.to_numpy())


def test_verificar_matriz_detecta_errores_de_contrato(modelo, series_ejemplo):
    columnas = columnas_del_modelo(modelo)
    X = procesar_series(series_ejemplo, columnas).variables
    assert verificar_matriz_modelo(X, columnas) == []

    con_dup = pd.concat([X.iloc[[0]], X.iloc[[0]]])
    assert any("duplicados" in e for e in verificar_matriz_modelo(con_dup, columnas))

    con_inf = X.copy()
    con_inf.iloc[0, 0] = np.inf
    assert any("infinitos" in e for e in verificar_matriz_modelo(con_inf, columnas))
