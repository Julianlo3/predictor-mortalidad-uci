"""Pruebas de la validación de entrada y de la clasificación de riesgo.

Ejecutar desde la raíz del repositorio:  python -m pytest -q
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.modelo import UMBRAL_ALERTA, cargar_modelo, columnas_del_modelo, nivel_de_riesgo, predecir
from src.validacion import validar

RAIZ = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def modelo():
    return cargar_modelo()


@pytest.fixture(scope="module")
def ejemplos():
    return pd.read_csv(RAIZ / "data" / "ejemplo_pacientes_sinteticos.csv")


def test_modelo_espera_158_variables(modelo):
    assert len(columnas_del_modelo(modelo)) == 158


def test_plantilla_tiene_las_columnas_del_modelo(modelo):
    plantilla = pd.read_csv(RAIZ / "data" / "plantilla_entrada.csv")
    assert list(plantilla.columns) == ["id_paciente"] + columnas_del_modelo(modelo)


def test_niveles_de_riesgo_usan_los_cortes_de_la_fase_4():
    p = np.array([0.0, 0.0999, 0.10, 0.2999, 0.30, 1.0])
    assert list(nivel_de_riesgo(p)) == ["Bajo", "Bajo", "Medio", "Medio", "Alto", "Alto"]
    assert UMBRAL_ALERTA == 0.142


def test_ejemplos_validos_y_prediccion(modelo, ejemplos):
    r = validar(ejemplos, columnas_del_modelo(modelo))
    assert r.valido, r.errores
    pred = predecir(modelo, r.datos)
    assert pred["probabilidad"].between(0, 1).all()
    assert set(pred["nivel_riesgo"]) <= {"Bajo", "Medio", "Alto"}
    assert (pred["alerta"] == (pred["probabilidad"] >= UMBRAL_ALERTA)).all()


def test_orden_de_columnas_no_cambia_la_prediccion(modelo, ejemplos):
    columnas = columnas_del_modelo(modelo)
    desordenado = ejemplos[["id_paciente"] + columnas[::-1]]
    a = predecir(modelo, validar(ejemplos, columnas).datos)["probabilidad"]
    b = predecir(modelo, validar(desordenado, columnas).datos)["probabilidad"]
    assert np.allclose(a.to_numpy(), b.to_numpy())


def test_rechaza_columnas_faltantes(modelo, ejemplos):
    r = validar(ejemplos.drop(columns=["gcs_ultimo", "age"]), columnas_del_modelo(modelo))
    assert not r.valido and "Faltan 2" in r.errores[0]


def test_rechaza_datos_escalados(modelo, ejemplos):
    columnas = columnas_del_modelo(modelo)
    escalado = ejemplos.copy()
    escalado[columnas] = (escalado[columnas] - escalado[columnas].mean()) / escalado[columnas].std()
    r = validar(escalado, columnas)
    assert not r.valido and "escalados" in r.errores[0]


def test_rechaza_texto_y_binarias_invalidas(modelo, ejemplos):
    columnas = columnas_del_modelo(modelo)
    con_texto = ejemplos.astype({"age": object})
    con_texto.loc[0, "age"] = "setenta"
    assert not validar(con_texto, columnas).valido
    binaria_mala = ejemplos.copy()
    binaria_mala.loc[0, "falta_gcs"] = 3
    assert not validar(binaria_mala, columnas).valido


def test_permite_datos_faltantes_y_avisa_fuera_de_rango(modelo, ejemplos):
    columnas = columnas_del_modelo(modelo)
    con_vacios = ejemplos.copy()
    con_vacios.loc[0, ["gcs_ultimo", "ph_mean", "weight"]] = np.nan
    con_vacios.loc[1, "heart_rate_mean"] = 400
    r = validar(con_vacios, columnas)
    assert r.valido
    assert any("fuera de los rangos" in a for a in r.avisos)
