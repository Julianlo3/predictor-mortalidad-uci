"""Pruebas de las dos formas de ingresar un paciente sin las 158 variables: series por hora y formulario.

La comprobación con los datos reales no está aquí, porque el repositorio no incluye datos de MIMIC-III. Se hizo
aplicando src/caracteristicas.py al CSV original completo con la partición de la Fase 3: el modelo dio en prueba
ROC-AUC 0,8353 y AUPRC 0,4944, las mismas cifras de la Fase 4. Con el formulario, sobre ese mismo grupo de prueba,
el AUPRC fue 0,479 y el nivel de riesgo coincidió en el 90 % de los pacientes.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.formulario import SENALES, campos_de, validar_formulario, variables_desde_formulario
from src.modelo import cargar_modelo, columnas_del_modelo, predecir
from src.series import procesar_series

RAIZ = Path(__file__).resolve().parents[1]
ANTROPY = ("_perm_ent", "_spec_ent", "_svd_ent", "_hjorth_mob", "_hjorth_comp", "_zerocross", "_petrosian_fd",
           "_katz_fd", "_higuchi_fd", "_dfa")


@pytest.fixture(scope="module")
def columnas():
    return columnas_del_modelo(cargar_modelo())


@pytest.fixture(scope="module")
def series():
    return pd.read_csv(RAIZ / "data" / "ejemplo_series_sinteticas.csv")


@pytest.fixture(scope="module")
def ejemplos():
    return pd.read_csv(RAIZ / "data" / "ejemplo_pacientes_sinteticos.csv").set_index("id_paciente")


# ---------------------------------------------------------------- Series por hora
def test_series_reproducen_las_158_variables(series, ejemplos, columnas):
    r = procesar_series(series, columnas)
    assert not r.errores, r.errores
    calculadas = r.variables.loc[ejemplos.index, columnas]
    assert np.allclose(calculadas.to_numpy(float), ejemplos[columnas].to_numpy(float), equal_nan=True, atol=1e-9)


def test_un_paciente_sin_id(series, columnas):
    uno = series[series["id_paciente"] == "SINT-01"].drop(columns="id_paciente")
    r = procesar_series(uno, columnas)
    assert not r.errores and len(r.variables) == 1
    assert any("un solo paciente" in a for a in r.avisos)


def test_series_descarta_horas_despues_de_48(series, columnas):
    uno = series[series["id_paciente"] == "SINT-01"].copy()
    extra = uno.iloc[[0]].assign(hours=60.0)
    r = procesar_series(pd.concat([uno, extra]), columnas)
    assert not r.errores and any("48 horas" in a for a in r.avisos)


@pytest.mark.parametrize("cambio, mensaje", [
    (lambda d: d.drop(columns="hours"), "obligatorias"),
    (lambda d: d.assign(gender=3), "género"),
    (lambda d: d.assign(age=np.where(d.index % 2 == 0, 60, 61)), "edad"),
    (lambda d: d.astype({"heart rate": object}).assign(**{"heart rate": "alta"}), "no son números"),
])
def test_series_rechaza_errores(series, columnas, cambio, mensaje):
    uno = series[series["id_paciente"] == "SINT-01"].reset_index(drop=True)
    r = procesar_series(cambio(uno), columnas)
    assert r.errores and any(mensaje in e for e in r.errores)


# ---------------------------------------------------------------- Formulario
def valores_desde_ejemplo(fila: pd.Series) -> dict:
    v = {"id_paciente": "prueba", "age": fila["age"], "gender": 2 if fila["gender_2"] == 1 else 1,
         "weight": None if pd.isna(fila["weight"]) else fila["weight"],
         "n_registros": int(round(np.expm1(fila["n_registros_log"])))}
    for s in SENALES:
        for c in campos_de(s):
            x = (fila[f"{s}_ult12_mean"] - fila[f"{s}_cambio"] if c == "primeras12_mean"
                 else fila["gcs_ultimo"] if c == "ultimo" else fila[f"{s}_{c}"])
            v[f"{s}_{c}"] = None if pd.isna(x) else float(x)
    return v


def test_formulario_conserva_lo_escrito(ejemplos, columnas):
    fila = ejemplos.loc["SINT-03"]
    X = variables_desde_formulario(valores_desde_ejemplo(fila), columnas)
    exactas = [c for c in columnas if not c.endswith(ANTROPY) and not c.startswith("shock_index")]
    assert np.allclose(X[exactas].to_numpy(float)[0], fila[exactas].to_numpy(float), equal_nan=True, atol=1e-9)
    assert X[[c for c in columnas if c.endswith(ANTROPY)]].isna().all(axis=None)
    assert 0 < X["shock_index_mean"].iloc[0] < 3


def test_formulario_solo_con_edad_y_genero(columnas):
    X = variables_desde_formulario({"age": 70.0, "gender": 1}, columnas)
    assert X["falta_gcs"].iloc[0] == 1 and X["falta_signos_vitales"].iloc[0] == 1
    p = predecir(cargar_modelo(), X)["probabilidad"].iloc[0]
    assert 0 <= p <= 1


def test_formulario_detecta_incoherencias():
    errores = validar_formulario({"age": 60.0, "gender": 1, "heart_rate_min": 120.0, "heart_rate_max": 80.0,
                                  "gcs_mean": 14.0, "gcs_min": 10.0, "gcs_max": 13.0})
    assert any("mínimo es mayor" in e for e in errores)
    assert any("promedio debe estar" in e for e in errores)
    assert validar_formulario({"age": None, "gender": None})  # edad y género obligatorios
