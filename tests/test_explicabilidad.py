"""Pruebas de Fase 3: explicabilidad local SHAP (Parte A), rangos clínicos UCI (Parte B) y gráficos."""
from pathlib import Path
import time

import numpy as np
import pandas as pd
import pytest

from src.explicabilidad import (
    LIMITE_NORMA_VISUAL,
    comparar_rangos_clinicos,
    crear_explicador,
    describir_variable,
    explicar_paciente,
    extraer_estimador_interno,
    formatear_valor_variable,
)
from src.modelo import cargar_modelo, columnas_del_modelo, predecir
from src.series import procesar_series
from src.ui.detalle import (
    COLOR_AUMENTA,
    COLOR_REDUCE,
    crear_grafico_rangos_clinicos,
    crear_grafico_shap,
)

RAIZ = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def modelo():
    return cargar_modelo()


@pytest.fixture(scope="module")
def explicador(modelo):
    return crear_explicador(modelo)


@pytest.fixture(scope="module")
def ejemplos_procesados(modelo):
    df = pd.read_csv(RAIZ / "data" / "ejemplo_series_sinteticas.csv")
    r = procesar_series(df, columnas_del_modelo(modelo))
    assert r.valido, r.errores
    pred = predecir(modelo, r.variables)
    return r.variables, pred


def test_todas_las_158_variables_tienen_traduccion_y_grupo(modelo):
    columnas = columnas_del_modelo(modelo)
    assert len(columnas) == 158
    infos = [describir_variable(c) for c in columnas]
    assert all(i.etiqueta and i.grupo for i in infos)
    assert len({i.grupo for i in infos}) == 13
    with pytest.raises(KeyError):
        describir_variable("variable_inexistente_xyz")


def test_formatear_valor_variable_casos_especiales():
    assert formatear_valor_variable("gcs_ultimo", np.nan) == "Sin dato"
    assert formatear_valor_variable("gender_2", 1) == "Código 2"
    assert formatear_valor_variable("gender_2", 0) == "Código 1"
    assert formatear_valor_variable("falta_gcs", 1) == "Sí (faltante)"
    assert formatear_valor_variable("falta_gcs", 0) == "No (medido)"
    assert formatear_valor_variable("n_registros_log", np.log1p(71)) == "71 reg."
    assert formatear_valor_variable("age", 79.7) == "79,7 años"
    assert formatear_valor_variable("ph_min", 7.31) == "7,31"


def test_shap_aditividad_exacta_y_monotonicidad_sigmoide(modelo, explicador, ejemplos_procesados):
    X, pred = ejemplos_procesados
    estimador, calibrador = extraer_estimador_interno(modelo)
    assert estimador.n_features_in_ == 158
    assert calibrador is not None and calibrador.a_ < 0

    puntajes = []
    probabilidades = []
    for id_pac in X.index:
        exp = explicar_paciente(modelo, X.loc[id_pac], explicador=explicador)
        assert exp.error_aditividad < 1e-10, id_pac
        assert np.isclose(exp.por_variable["shap"].sum(), exp.por_grupo["shap"].sum(), atol=1e-12)
        assert np.isclose(
            exp.valor_base_log_odds + exp.por_grupo["shap"].sum(),
            exp.puntaje_log_odds,
            atol=1e-10,
        )
        assert np.isclose(exp.probabilidad_calibrada, pred.loc[id_pac, "probabilidad"], atol=1e-9)
        assert exp.pendiente_calibracion is not None and exp.pendiente_calibracion < 0
        puntajes.append(exp.puntaje_log_odds)
        probabilidades.append(exp.probabilidad_calibrada)

    # Monotonicidad estricta: mayor log-odds interno implica mayor probabilidad calibrada
    orden = np.argsort(puntajes)
    probs_ordenadas = np.array(probabilidades)[orden]
    assert np.all(np.diff(probs_ordenadas) >= 0)


def test_coherencia_clinica_estable_vs_critico(modelo, explicador, ejemplos_procesados):
    X, _ = ejemplos_procesados

    exp_estable = explicar_paciente(modelo, X.loc["SINT-04"], explicador=explicador)
    assert exp_estable.por_variable["shap"].sum() < 0
    gcs_estable = exp_estable.por_grupo.set_index("grupo").loc["Escala de Glasgow", "shap"]
    assert gcs_estable < 0

    exp_critico = explicar_paciente(modelo, X.loc["SINT-06"], explicador=explicador)
    assert exp_critico.por_variable["shap"].sum() > 0
    assert exp_critico.por_grupo.iloc[0]["grupo"] == "Escala de Glasgow"
    assert exp_critico.por_grupo.iloc[0]["shap"] > 0
    assert exp_critico.top_aumentan.iloc[0]["variable"] == "gcs_ultimo"

    # Paciente crítico sin Glasgow (NaN en gcs_*): debe explicar sin error y formatear "Sin dato"
    exp_sin_gcs = explicar_paciente(modelo, X.loc["SINT-03"], explicador=explicador)
    assert exp_sin_gcs.error_aditividad < 1e-10
    assert exp_sin_gcs.por_variable["shap"].sum() > 0
    fila_gcs = exp_sin_gcs.por_variable.set_index("variable").loc["gcs_ultimo"]
    assert fila_gcs["valor_texto"] == "Sin dato"


def test_explicabilidad_paciente_muy_incompleto(modelo, explicador):
    columnas = columnas_del_modelo(modelo)
    df_min = pd.DataFrame([
        {"icustay": "MIN-1", "hours": 1.0, "age": 72.0, "gender": 1, "heart rate": 105.0},
        {"icustay": "MIN-1", "hours": 10.0, "age": 72.0, "gender": 1, "heart rate": 112.0},
        {"icustay": "MIN-1", "hours": 20.0, "age": 72.0, "gender": 1, "heart rate": 118.0},
    ])
    r = procesar_series(df_min, columnas)
    assert r.valido
    fila_x = r.variables.loc["MIN-1"]

    exp = explicar_paciente(modelo, fila_x, explicador=explicador)
    assert exp.error_aditividad < 1e-10
    assert np.isfinite(exp.por_variable["shap"]).all()
    assert comparar_rangos_clinicos(fila_x).empty


def test_comparar_rangos_clinicos_normalizacion_y_recorte(ejemplos_procesados):
    X, _ = ejemplos_procesados
    df_crit = comparar_rangos_clinicos(X.loc["SINT-06"]).set_index("variable")
    assert df_crit.loc["gcs_ultimo", "estado"] == "Por debajo del rango"
    assert df_crit.loc["gcs_ultimo", "pos_norm"] < 0
    assert bool(df_crit.loc["gcs_ultimo", "recortado"]) is True
    assert df_crit.loc["gcs_ultimo", "pos_visual"] == LIMITE_NORMA_VISUAL[0]

    assert df_crit.loc["shock_index_ult12_max", "estado"] == "Por encima del rango"
    assert df_crit.loc["shock_index_ult12_max", "pos_norm"] > 1

    df_est = comparar_rangos_clinicos(X.loc["SINT-04"]).set_index("variable")
    assert df_est.loc["gcs_ultimo", "estado"] == "Dentro del rango"
    assert 0.0 <= df_est.loc["gcs_ultimo", "pos_norm"] <= 1.0
    assert bool(df_est.loc["gcs_ultimo", "recortado"]) is False


def test_graficos_shap_y_rangos_clinicos_renderizan_limpio(modelo, explicador, ejemplos_procesados):
    X, _ = ejemplos_procesados
    exp = explicar_paciente(modelo, X.loc["SINT-06"], explicador=explicador)

    fig_g = crear_grafico_shap(exp, modo="grupos", max_barras=8)
    assert len(fig_g.data[0].x) <= 8
    rango_x = fig_g.layout.xaxis.range
    assert np.isclose(rango_x[0], -rango_x[1])
    for val, col in zip(fig_g.data[0].x, fig_g.data[0].marker.color):
        assert col == (COLOR_AUMENTA if val > 0 else COLOR_REDUCE)

    fig_v = crear_grafico_shap(exp, modo="variables", max_barras=10)
    assert len(fig_v.data[0].x) == 10
    assert any("Último Glasgow" in y for y in fig_v.data[0].y)

    df_rangos = comparar_rangos_clinicos(X.loc["SINT-06"])
    fig_r = crear_grafico_rangos_clinicos(df_rangos)
    trace = fig_r.data[0]
    assert len(trace.x) == len(df_rangos)
    assert "diamond" in list(trace.marker.symbol)
    assert "middle left" in list(trace.textposition)


def test_latencia_explicador_cacheado_menor_a_1s(modelo, explicador, ejemplos_procesados):
    X, _ = ejemplos_procesados
    t0 = time.perf_counter()
    explicar_paciente(modelo, X.loc["SINT-06"], explicador=explicador)
    duracion = time.perf_counter() - t0
    assert duracion < 1.0, f"Explicación demasiado lenta: {duracion:.3f} s"
