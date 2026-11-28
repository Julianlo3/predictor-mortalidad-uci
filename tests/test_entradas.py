"""Pruebas del flujo unificado de entradas: carga de CSV por hora y formulario manual horario."""
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import src.caracteristicas as caracteristicas
from src.formulario import (
    HORAS_INICIALES,
    MIN_REGISTROS_FORMULARIO,
    combinar_pacientes_manuales,
    construir_series_desde_formulario,
    guardar_paciente_manual,
    resumen_pacientes_manuales,
    tabla_desde_serie_ejemplo,
    tabla_inicial_vacia,
)
from src.modelo import cargar_modelo, columnas_del_modelo, predecir
from src.series import leer_csv_series, procesar_series

RAIZ = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def modelo():
    return cargar_modelo()


@pytest.fixture(scope="module")
def columnas(modelo):
    return columnas_del_modelo(modelo)


@pytest.fixture(scope="module")
def series():
    return pd.read_csv(RAIZ / "data" / "ejemplo_series_sinteticas.csv")


# ---------------------------------------------------------------- Carga CSV (series por hora)
def test_un_paciente_sin_id_y_soporte_icustay_o_id(series, columnas):
    uno = series[series["icustay"] == "SINT-01"].copy()

    r_sin_id = procesar_series(uno.drop(columns="icustay"), columnas)
    assert r_sin_id.valido and len(r_sin_id.variables) == 1
    assert any("un solo paciente" in a for a in r_sin_id.avisos)

    r_id_pac = procesar_series(uno.rename(columns={"icustay": "id_paciente"}), columnas)
    assert r_id_pac.valido and list(r_id_pac.variables.index) == ["SINT-01"]

    r_id = procesar_series(uno.rename(columns={"icustay": "id"}), columnas)
    assert r_id.valido and list(r_id.variables.index) == ["SINT-01"]


def test_formato_exacto_dataset_original_18_columnas_e_icustay_float(series, columnas):
    uno = series[series["icustay"] == "SINT-01"].copy()
    uno["icustay"] = 282372.0
    uno["day"] = np.where(uno["hours"] <= 24, 1, 2)
    uno["height"] = np.nan
    uno["mortality"] = 1
    r = procesar_series(uno, columnas)
    assert r.valido, r.errores
    assert list(r.variables.index) == ["282372"]
    assert any("day, height, mortality" in a and "no se tendrán en cuenta" in a for a in r.avisos)


def test_leer_csv_series_detecta_filas_con_mas_columnas_que_encabezado():
    csv_desalineado = StringIO(
        "icustay,hours,age,gender,heart rate\n"
        "282372.0,0.5,60.0,15.0,,139.0,84.0,100.0\n"
    )
    df, error = leer_csv_series(csv_desalineado)
    assert df is None and error is not None
    assert "más columnas" in error


def test_trunca_edad_mayor_a_90_con_aviso(series, columnas):
    uno = series[series["icustay"] == "SINT-01"].copy()
    uno["age"] = 96.0
    r = procesar_series(uno, columnas)
    assert r.valido, r.errores
    assert r.variables.loc["SINT-01", "age"] == 90.0
    assert any("truncó la edad a 90" in a for a in r.avisos)


def test_avisa_limpieza_fisiologica_y_presion_invertida(series, columnas):
    uno = series[series["icustay"] == "SINT-01"].reset_index(drop=True).copy()
    uno.loc[0, "systolic BP"] = 60.0
    uno.loc[0, "diastolic BP"] = 90.0
    uno.loc[1, "heart rate"] = 400.0
    r = procesar_series(uno, columnas)
    assert r.valido, r.errores
    assert any("sistólica era menor que la diastólica" in a for a in r.avisos)
    assert any("fuera de los rangos fisiológicos" in a and "heart rate" in a for a in r.avisos)


def test_series_descarta_horas_despues_de_48(series, columnas):
    uno = series[series["icustay"] == "SINT-01"].copy()
    extra = uno.iloc[[0]].assign(hours=60.0)
    r = procesar_series(pd.concat([uno, extra]), columnas)
    assert r.valido and any("0 a 48 horas" in a for a in r.avisos)


def test_rechaza_archivo_preagregado_con_mensaje_claro(columnas):
    df_158 = pd.DataFrame([{c: 1.0 for c in columnas}])
    r = procesar_series(df_158, columnas)
    assert not r.valido
    assert any("resumidas o preprocesadas" in e for e in r.errores)


def test_no_silencia_falta_de_antropy(series, columnas, monkeypatch):
    def _fallar():
        raise ModuleNotFoundError("No module named 'antropy'")

    monkeypatch.setattr(caracteristicas, "_cargar_antropy", _fallar)
    uno = series[series["icustay"] == "SINT-01"].copy()
    with pytest.raises(ModuleNotFoundError):
        procesar_series(uno, columnas)


@pytest.mark.parametrize("cambio, mensaje", [
    (lambda d: d.drop(columns="hours"), "obligatorias"),
    (lambda d: d.assign(gender=3), "género"),
    (lambda d: d.assign(age=0), "mayor a 0"),
    (lambda d: d.assign(age=np.where(d.index % 2 == 0, 60, 61)), "edad"),
    (lambda d: d.astype({"heart rate": object}).assign(**{"heart rate": "alta"}), "no son números"),
    (lambda d: d.assign(**{"heart rate": np.inf}), "infinitos"),
])
def test_series_rechaza_errores(series, columnas, cambio, mensaje):
    uno = series[series["icustay"] == "SINT-01"].reset_index(drop=True)
    r = procesar_series(cambio(uno), columnas)
    assert not r.valido and any(mensaje in e for e in r.errores)


# ---------------------------------------------------------------- Formulario manual horario
def test_tabla_inicial_tiene_5_filas_guia_vacias():
    tabla = tabla_inicial_vacia()
    assert len(tabla) == 5
    assert list(tabla["hours"]) == list(HORAS_INICIALES)
    assert tabla.drop(columns="hours").isna().all(axis=None)


def test_formulario_exige_minimo_3_instancias_y_acepta_nulos(modelo, columnas):
    tabla = tabla_inicial_vacia()
    # Solo 2 filas con mediciones -> debe rechazarse
    tabla.loc[0, "heart rate"] = 88.0
    tabla.loc[1, "heart rate"] = 92.0
    df_2, errores_2 = construir_series_desde_formulario("PAC-1", 68.0, 1, None, tabla)
    assert df_2 is None and any(f"al menos {MIN_REGISTROS_FORMULARIO}" in e for e in errores_2)

    # 3 filas con mediciones y múltiples nulos (sin glucosa, sin pH, sin peso, sin Glasgow en 1 fila) -> válido
    tabla.loc[0, ["systolic BP", "glasgow coma scale"]] = [110.0, 14]
    tabla.loc[1, ["systolic BP"]] = [105.0]
    tabla.loc[2, ["heart rate", "systolic BP", "glasgow coma scale"]] = [96.0, 100.0, 13]
    df_3, errores_3 = construir_series_desde_formulario("PAC-1", 95.0, 2, None, tabla)
    assert not errores_3 and len(df_3) == 3

    r = procesar_series(df_3, columnas)
    assert r.valido, r.errores
    assert r.variables.loc["PAC-1", "age"] == 90.0
    assert r.variables.loc["PAC-1", "falta_gcs"] == 0
    assert r.variables.loc["PAC-1", "falta_peso"] == 1
    assert np.isclose(r.variables.loc["PAC-1", "shock_index_mean"], np.mean([88 / 110, 92 / 105, 96 / 100]))
    pred = predecir(modelo, r.variables)
    assert 0 <= pred.loc["PAC-1", "probabilidad"] <= 1


def test_formulario_rechaza_horas_repetidas_y_glasgow_decimal():
    tabla = pd.DataFrame([
        {"hours": 1.0, "heart rate": 80.0, "glasgow coma scale": 14.5},
        {"hours": 1.0, "heart rate": 82.0, "glasgow coma scale": 14.0},
        {"hours": 1.0, "heart rate": 84.0, "glasgow coma scale": 13.0},
    ])
    df, errores = construir_series_desde_formulario("PAC-2", 60.0, 1, 70.0, tabla)
    assert df is None
    assert any("momentos distintos" in e for e in errores)
    assert any("entero" in e for e in errores)


def test_formulario_desde_ejemplo_reproduce_prediccion_exacta(modelo, series, columnas):
    demo, tabla = tabla_desde_serie_ejemplo(series, "SINT-03")
    df_form, errores = construir_series_desde_formulario(
        demo["id_paciente"], demo["age"], demo["gender"], demo["weight"], tabla
    )
    assert not errores
    r_form = procesar_series(df_form, columnas)
    r_csv = procesar_series(series[series["icustay"] == "SINT-03"], columnas)
    assert r_form.valido and r_csv.valido
    p_form = predecir(modelo, r_form.variables)["probabilidad"].iloc[0]
    p_csv = predecir(modelo, r_csv.variables)["probabilidad"].iloc[0]
    assert np.isclose(p_form, p_csv, atol=1e-9)


def test_formulario_multipaciente_agregar_editar_renombrar_y_evaluar(modelo, columnas):
    pacientes: dict[str, dict] = {}

    t1 = tabla_inicial_vacia()
    t1.loc[0:2, "heart rate"] = [82.0, 80.0, 78.0]
    t1.loc[0:2, "systolic BP"] = [120.0, 122.0, 124.0]
    t1.loc[0:2, "glasgow coma scale"] = [15, 15, 15]
    id1, err1 = guardar_paciente_manual(pacientes, None, 50.0, 1, 75.0, t1)
    assert not err1 and id1 == "PAC-01"

    t2 = tabla_inicial_vacia()
    t2.loc[0:2, "heart rate"] = [115.0, 122.0, 128.0]
    t2.loc[0:2, "systolic BP"] = [95.0, 88.0, 82.0]
    t2.loc[0:2, "glasgow coma scale"] = [8, 6, 5]
    id2, err2 = guardar_paciente_manual(pacientes, "UCI-99", 78.0, 2, None, t2)
    assert not err2 and id2 == "UCI-99"

    # Rechaza duplicar un ID ya existente si no está en modo edición
    id_dup, err_dup = guardar_paciente_manual(pacientes, "UCI-99", 60.0, 1, None, t1)
    assert id_dup is None and any("Ya existe" in e for e in err_dup)

    # Editar y renombrar PAC-01 -> PAC-01-ED con nuevos valores
    t1_edit = t1.copy()
    t1_edit.loc[2, "heart rate"] = 90.0
    id1_nuevo, err_edit = guardar_paciente_manual(
        pacientes, "PAC-01-ED", 52.0, 1, 76.0, t1_edit, editando_id="PAC-01"
    )
    assert not err_edit and id1_nuevo == "PAC-01-ED"
    assert "PAC-01" not in pacientes and len(pacientes) == 2

    resumen = resumen_pacientes_manuales(pacientes)
    assert list(resumen["icustay"]) == ["UCI-99", "PAC-01-ED"]

    combinado = combinar_pacientes_manuales(pacientes)
    r = procesar_series(combinado, columnas)
    assert r.valido, r.errores
    pred = predecir(modelo, r.variables)
    assert set(pred.index) == {"UCI-99", "PAC-01-ED"}
    assert pred.loc["UCI-99", "probabilidad"] > pred.loc["PAC-01-ED", "probabilidad"]
