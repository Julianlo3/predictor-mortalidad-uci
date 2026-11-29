"""Pruebas de Fase 2: metadatos individuales, resultados filtrables, contexto clínico y detalle."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.caracteristicas import MIN_PUNTOS
from src.detalle import (
    construir_opciones_pacientes,
    csv_exportar_resultados,
    describir_zona_riesgo,
    formato_rango_horas,
    observaciones_paciente,
    ordenar_y_filtrar_resultados,
    resumen_contexto_paciente,
    resumen_lote_resultados,
    tabla_variables_detalle,
)
from src.modelo import UMBRAL_ALERTA, cargar_modelo, columnas_del_modelo, predecir
from src.series import MEDICIONES, procesar_series
from src.ui.detalle import crear_grafico_riesgo

RAIZ = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def modelo():
    return cargar_modelo()


@pytest.fixture(scope="module")
def columnas(modelo):
    return columnas_del_modelo(modelo)


@pytest.fixture(scope="module")
def series_ejemplo():
    return pd.read_csv(RAIZ / "data" / "ejemplo_series_sinteticas.csv")


def _crear_lote_mixto() -> pd.DataFrame:
    """Construye un lote con 4 pacientes que ejercitan todos los casos borde de Fase 2."""
    filas = []

    # 1) P-OK: 24 registros completos (horas 1..47), edad 65, todo en rango
    for i in range(24):
        filas.append({
            "icustay": "P-OK",
            "hours": 1.0 + 2.0 * i,
            "age": 65.0,
            "gender": 1,
            "weight": 78.0,
            "heart rate": 78.0 + (i % 4),
            "systolic BP": 122.0 + (i % 3),
            "diastolic BP": 74.0 + (i % 2),
            "mean BP": 90.0,
            "respiratory rate": 16.0,
            "oxygen saturation": 98.0,
            "temperature": 36.8,
            "glucose": 110.0,
            "pH": 7.40,
            "glasgow coma scale": 15.0,
        })

    # 2) P-POCOS: 5 registros válidos (horas 1..24, sin últimas 12 h), edad 96 (>90),
    #    1 presión invertida, 1 HR fuera de rango, 2 filas > 48 h y 1 fila duplicada exacta
    base_pocos = [
        (1.0, 88.0, 70.0, 95.0, 14.0),   # systolic < diastolic -> 1 presión invertida
        (6.0, 400.0, 118.0, 72.0, 14.0), # heart rate > 250 -> 1 fuera de rango
        (12.0, 92.0, 115.0, 70.0, 13.0),
        (18.0, 94.0, 112.0, 68.0, 13.0),
        (24.0, 90.0, 116.0, 71.0, 14.0),
    ]
    for h, hr, sbp, dbp, gcs in base_pocos:
        filas.append({
            "icustay": "P-POCOS",
            "hours": h,
            "age": 96.0,
            "gender": 2,
            "weight": np.nan,
            "heart rate": hr,
            "systolic BP": sbp,
            "diastolic BP": dbp,
            "mean BP": 85.0,
            "respiratory rate": 18.0,
            "oxygen saturation": 96.0,
            "temperature": 37.0,
            "glucose": np.nan,
            "pH": np.nan,
            "glasgow coma scale": gcs,
        })
    # Duplicado exacto de la última fila (construir_variables lo elimina; n_registros debe seguir siendo 5)
    filas.append(dict(filas[-1]))
    # Dos filas fuera de 48 h
    for h_extra in (52.0, 60.0):
        filas.append({**filas[-1], "hours": h_extra})

    # 3) P-JOVEN: 4 registros (horas 2..40), edad 12 (<15), sin Glasgow y sin heart rate
    for h in (2.0, 14.0, 28.0, 40.0):
        filas.append({
            "icustay": "P-JOVEN",
            "hours": h,
            "age": 12.0,
            "gender": 1,
            "weight": 42.0,
            "heart rate": np.nan,
            "systolic BP": 105.0,
            "diastolic BP": 65.0,
            "mean BP": 78.0,
            "respiratory rate": 19.0,
            "oxygen saturation": 97.0,
            "temperature": np.nan,
            "glucose": np.nan,
            "pH": np.nan,
            "glasgow coma scale": np.nan,
        })

    # 4) P-FUERA: únicamente registros después de la hora 48 (debe omitirse sin romper alineación)
    for h in (50.0, 56.0):
        filas.append({
            "icustay": "P-FUERA",
            "hours": h,
            "age": 55.0,
            "gender": 1,
            "weight": 70.0,
            "heart rate": 80.0,
            "systolic BP": 120.0,
            "diastolic BP": 75.0,
            "mean BP": 90.0,
            "respiratory rate": 16.0,
            "oxygen saturation": 98.0,
            "temperature": 36.7,
            "glucose": 100.0,
            "pH": 7.40,
            "glasgow coma scale": 15.0,
        })

    return pd.DataFrame(filas)


def test_metadatos_individuales_en_lote_mixto_y_paciente_fuera_48h(columnas):
    r = procesar_series(_crear_lote_mixto(), columnas)
    assert r.valido, r.errores
    assert r.metadatos is not None
    assert list(r.metadatos.index) == list(r.variables.index)
    assert set(r.metadatos.index) == {"P-OK", "P-POCOS", "P-JOVEN"}
    assert any("P-FUERA" in a for a in r.avisos)

    # P-OK: completo y limpio
    m_ok = r.metadatos.loc["P-OK"]
    assert m_ok["n_registros"] == 24
    assert m_ok["hora_min"] == 1.0 and m_ok["hora_max"] == 47.0
    assert m_ok["edad_original"] == 65.0
    assert not m_ok["edad_truncada"] and not m_ok["edad_menor_15"]
    assert not m_ok["sin_complejidad"] and not m_ok["sin_glasgow"] and not m_ok["sin_ult12"]
    assert m_ok["n_descartadas_fisiologicas"] == 0
    assert m_ok["variables_medidas"] == len(MEDICIONES)

    # P-POCOS: 5 registros (deduplicados), sin últimas 12 h, edad 96 -> truncada, limpieza fisiológica y >48 h
    m_poc = r.metadatos.loc["P-POCOS"]
    assert m_poc["n_registros"] == 5
    assert int(round(np.expm1(r.variables.loc["P-POCOS", "n_registros_log"]))) == 5
    assert m_poc["hora_min"] == 1.0 and m_poc["hora_max"] == 24.0
    assert m_poc["n_filas_fuera_48h"] == 2
    assert m_poc["edad_original"] == 96.0 and bool(m_poc["edad_truncada"]) is True
    assert bool(m_poc["sin_complejidad"]) is True and bool(m_poc["sin_ult12"]) is True
    assert m_poc["n_presion_invertida"] == 1 and m_poc["n_fuera_rango"] == 1
    assert m_poc["n_descartadas_fisiologicas"] == 2

    # P-JOVEN: < 15 años, sin Glasgow, sin frecuencia cardíaca
    m_jov = r.metadatos.loc["P-JOVEN"]
    assert m_jov["n_registros"] == 4
    assert m_jov["edad_original"] == 12.0 and bool(m_jov["edad_menor_15"]) is True
    assert bool(m_jov["sin_glasgow"]) is True and bool(m_jov["sin_signos_vitales"]) is True
    assert bool(m_jov["sin_complejidad"]) is True and bool(m_jov["sin_ult12"]) is False


def test_metadatos_paridad_n_registros_en_ejemplos_sinteticos(series_ejemplo, columnas):
    r = procesar_series(series_ejemplo, columnas)
    assert r.valido and r.metadatos is not None
    reconstruidos = np.round(np.expm1(r.variables["n_registros_log"])).astype(int)
    assert (r.metadatos["n_registros"] == reconstruidos).all()
    # SINT-01, SINT-03 y SINT-10 no tienen Glasgow en los ejemplos sintéticos
    assert set(r.metadatos.index[r.metadatos["sin_glasgow"]]) == {"SINT-01", "SINT-03", "SINT-10"}


def test_contexto_paciente_y_tabla_detalle_cubren_avisos_y_estados(modelo, columnas):
    r = procesar_series(_crear_lote_mixto(), columnas)
    pred = predecir(modelo, r.variables)

    ctx_ok = resumen_contexto_paciente(r.variables.loc["P-OK"], pred.loc["P-OK"], r.metadatos.loc["P-OK"])
    assert ctx_ok.avisos == ()
    assert ctx_ok.cobertura_horas == "1 – 47 h"
    assert ctx_ok.variables_detalle_disponibles == ctx_ok.total_variables_detalle

    ctx_poc = resumen_contexto_paciente(r.variables.loc["P-POCOS"], pred.loc["P-POCOS"], r.metadatos.loc["P-POCOS"])
    codigos_poc = {a.codigo for a in ctx_poc.avisos}
    assert {"sin_ult12", "sin_complejidad", "edad_truncada", "limpieza_fisiologica", "filas_fuera_48h"} <= codigos_poc
    tabla_poc = tabla_variables_detalle(r.variables.loc["P-POCOS"], ctx_poc)
    fila_edad_poc = tabla_poc[tabla_poc["Variable"] == "Edad"].iloc[0]
    assert "90,0 años (orig. 96)" == fila_edad_poc["Valor"]
    assert fila_edad_poc["Estado"] == "Truncada a 90"

    ctx_jov = resumen_contexto_paciente(r.variables.loc["P-JOVEN"], pred.loc["P-JOVEN"], r.metadatos.loc["P-JOVEN"])
    codigos_jov = {a.codigo for a in ctx_jov.avisos}
    assert {"sin_glasgow", "sin_signos_vitales", "sin_complejidad", "edad_menor_15"} <= codigos_jov
    tabla_jov = tabla_variables_detalle(r.variables.loc["P-JOVEN"], ctx_jov)
    fila_edad_jov = tabla_jov[tabla_jov["Variable"] == "Edad"].iloc[0]
    assert fila_edad_jov["Estado"] == "Fuera de dominio (< 15)"
    # Sin Glasgow: las filas de Glasgow deben quedar como "Sin dato"
    assert tabla_jov.loc[tabla_jov["Variable"].str.contains("Glasgow"), "Estado"].eq("Sin dato").all()


def test_contexto_paciente_muy_incompleto_y_fallback_sin_metadatos(modelo, columnas):
    # Paciente mínimo: 3 filas con solo frecuencia cardíaca en horas 1, 10, 20
    df_min = pd.DataFrame([
        {"icustay": "MIN-1", "hours": 1.0, "age": 72.0, "gender": 1, "heart rate": 105.0},
        {"icustay": "MIN-1", "hours": 10.0, "age": 72.0, "gender": 1, "heart rate": 112.0},
        {"icustay": "MIN-1", "hours": 20.0, "age": 72.0, "gender": 1, "heart rate": 118.0},
    ])
    r = procesar_series(df_min, columnas)
    assert r.valido
    pred = predecir(modelo, r.variables)

    # Con metadatos
    ctx = resumen_contexto_paciente(r.variables.loc["MIN-1"], pred.loc["MIN-1"], r.metadatos.loc["MIN-1"])
    codigos = {a.codigo for a in ctx.avisos}
    assert {"sin_glasgow", "sin_ult12", "sin_complejidad", "datos_muy_incompletos"} <= codigos
    assert ctx.variables_detalle_disponibles == 1  # solo edad

    # Fallback sin metadatos (meta=None)
    ctx_fallback = resumen_contexto_paciente(r.variables.loc["MIN-1"], pred.loc["MIN-1"], fila_meta=None)
    assert ctx_fallback.n_registros == 3
    assert ctx_fallback.cobertura_horas == "—"
    assert ctx_fallback.sin_complejidad and ctx_fallback.sin_glasgow and ctx_fallback.sin_ult12


def test_zonas_de_riesgo_y_formato_horas():
    assert "Riesgo bajo" in describir_zona_riesgo(0.05, "Bajo", False)
    assert "sin alerta" in describir_zona_riesgo(0.12, "Medio", False)
    assert "con alerta" in describir_zona_riesgo(0.20, "Medio", True)
    assert "Riesgo alto" in describir_zona_riesgo(0.55, "Alto", True)
    assert formato_rango_horas(0.5, 47.5) == "0,5 – 47,5 h"
    assert formato_rango_horas(1.0, 48.0) == "1 – 48 h"
    assert formato_rango_horas(12.0, 12.0) == "12 h"
    assert formato_rango_horas(None, None) == "—"


def test_resultados_orden_filtros_resumen_y_csv_compatible(modelo, series_ejemplo, columnas):
    r = procesar_series(series_ejemplo, columnas)
    pred = predecir(modelo, r.variables)

    tabla = ordenar_y_filtrar_resultados(pred, meta=r.metadatos)
    assert list(tabla.columns) == ["Probabilidad", "Nivel de riesgo", "Alerta", "Registros (48 h)", "Observaciones"]
    assert tabla["Probabilidad"].is_monotonic_decreasing
    assert "Sin Glasgow" in tabla.loc["SINT-03", "Observaciones"]
    assert tabla.loc["SINT-06", "Observaciones"] == "—"

    solo_alto = ordenar_y_filtrar_resultados(pred, meta=r.metadatos, niveles=["Alto"])
    assert not solo_alto.empty and solo_alto["Nivel de riesgo"].eq("Alto").all()

    solo_alerta = ordenar_y_filtrar_resultados(pred, meta=r.metadatos, solo_alerta=True)
    assert solo_alerta["Alerta"].eq("Sí").all()
    assert (solo_alerta["Probabilidad"] >= UMBRAL_ALERTA).all()

    vacio = ordenar_y_filtrar_resultados(pred, meta=r.metadatos, niveles=["Bajo"], solo_alerta=True)
    assert vacio.empty

    # CSV exportado siempre mantiene las 4 columnas limpias y todos los pacientes
    csv_df = csv_exportar_resultados(pred)
    assert list(csv_df.columns) == ["icustay", "Probabilidad", "Nivel de riesgo", "Alerta"]
    assert len(csv_df) == len(pred)
    assert csv_df["Probabilidad"].is_monotonic_decreasing

    resumen = resumen_lote_resultados(pred, meta=r.metadatos)
    assert resumen["total"] == 12
    assert sum(resumen["por_nivel"].values()) == 12
    assert resumen["medio_sin_alerta"] > 0  # SINT-02, SINT-05, SINT-11 están entre 10 % y 14,2 %
    assert resumen["con_observaciones"] == 3  # SINT-01, SINT-03, SINT-10 sin Glasgow

    opciones = construir_opciones_pacientes(pred)
    assert len(opciones) == 12
    pos_primero, etiqueta_primero = opciones[0]
    assert pred.iloc[pos_primero]["probabilidad"] == pred["probabilidad"].max()
    assert "Alto · Alerta" in etiqueta_primero
    assert observaciones_paciente(None) == []


@pytest.mark.parametrize("prob, nivel, alerta, pos_esperada", [
    (0.01, "Bajo", False, "middle right"),
    (0.079, "Bajo", False, "middle right"),
    (0.12, "Medio", False, "top center"),
    (0.142, "Medio", True, "top center"),
    (0.55, "Alto", True, "top center"),
    (0.95, "Alto", True, "middle left"),
    (1.0, "Alto", True, "middle left"),
])
def test_grafico_riesgo_posiciones_sin_recortes(prob, nivel, alerta, pos_esperada):
    fig = crear_grafico_riesgo(prob, nivel, alerta)
    assert fig.data[0].textposition == pos_esperada
    anotaciones = {a.text: a for a in fig.layout.annotations}
    assert anotaciones["Bajo"].y > 1.0 and anotaciones["Bajo"].xanchor == "left"
    assert anotaciones["Medio"].y > 1.0
    assert anotaciones["Alto"].y > 1.0
    anot_alerta = next(a for k, a in anotaciones.items() if "Alerta" in k)
    assert anot_alerta.y < 0.0
    assert MIN_PUNTOS == 20


def test_aviso_especifico_cuando_falta_solo_fc_en_ultimas_12h(modelo, columnas):
    # Registros hasta hora 44 (hay datos > 36 h), pero heart rate solo hasta la hora 24
    df = pd.DataFrame([
        {"icustay": "FC-PARCIAL", "hours": 4.0, "age": 60.0, "gender": 1, "heart rate": 85.0, "systolic BP": 120.0, "glasgow coma scale": 14.0},
        {"icustay": "FC-PARCIAL", "hours": 24.0, "age": 60.0, "gender": 1, "heart rate": 90.0, "systolic BP": 118.0, "glasgow coma scale": 14.0},
        {"icustay": "FC-PARCIAL", "hours": 44.0, "age": 60.0, "gender": 1, "heart rate": np.nan, "systolic BP": 115.0, "glasgow coma scale": 14.0},
    ])
    r = procesar_series(df, columnas)
    assert r.valido and r.metadatos is not None
    pred = predecir(modelo, r.variables)
    ctx = resumen_contexto_paciente(
        r.variables.loc["FC-PARCIAL"], pred.loc["FC-PARCIAL"], r.metadatos.loc["FC-PARCIAL"]
    )
    codigos = {a.codigo for a in ctx.avisos}
    assert "sin_ult12" not in codigos
    assert "sin_fc_ult12" in codigos
    assert "sin_signos_vitales" not in codigos


def test_desempate_orden_resultados_y_estilos_ui(modelo, series_ejemplo, columnas):
    from src.ui.detalle import _estilo_estado_detalle
    from src.ui.evaluar import _estilo_tabla_resultados

    pred_empate = pd.DataFrame(
        {
            "probabilidad": [0.25, 0.25, 0.08],
            "nivel_riesgo": ["Medio", "Medio", "Bajo"],
            "alerta": [True, True, False],
        },
        index=pd.Index(["PAC-B", "PAC-A", "PAC-C"], name="icustay"),
    )
    opciones = construir_opciones_pacientes(pred_empate)
    assert [pred_empate.index[pos] for pos, _ in opciones] == ["PAC-A", "PAC-B", "PAC-C"]

    # Validar que los estiladores de resultados y detalle se aplican sin errores
    r = procesar_series(series_ejemplo, columnas)
    pred = predecir(modelo, r.variables)
    tabla = ordenar_y_filtrar_resultados(pred, meta=r.metadatos)
    html_res = _estilo_tabla_resultados(tabla).to_html()
    assert "SINT-06" in html_res and "Sin Glasgow" in html_res

    assert "#C0392B" in _estilo_estado_detalle("Fuera del rango")
    assert "#C0392B" in _estilo_estado_detalle("Fuera de dominio (< 15)")
    assert "#E08A1E" in _estilo_estado_detalle("Truncada a 90")
    assert "gray" in _estilo_estado_detalle("Sin dato")
    assert _estilo_estado_detalle("Dentro del rango") == ""
