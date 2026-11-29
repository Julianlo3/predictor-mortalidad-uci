"""Advertencias de confiabilidad para pacientes con pocos registros y para el formulario."""
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src.detalle import resumen_contexto_paciente, resumen_lote_resultados, texto_pocos_registros
from src.modelo import cargar_modelo, columnas_del_modelo, predecir
from src.referencias import AVISO_FORMULARIO, LIMITACIONES
from src.series import procesar_series
from src.ui.evaluar import texto_lote_pocos_registros
from src.ui.sobre_modelo import _TITULOS_LIMITACIONES

RAIZ = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def lote():
    """Cuatro pacientes simulados con 1, 3, 19 y 20 registros."""
    series = pd.read_csv(RAIZ / "data" / "ejemplo_series_sinteticas.csv")
    base = series[series["icustay"] == "SINT-01"].dropna(subset=["heart rate"])
    partes = [base.head(n).assign(icustay=f"P{n:02d}") for n in (1, 3, 19, 20)]
    modelo = cargar_modelo()
    r = procesar_series(pd.concat(partes, ignore_index=True), columnas_del_modelo(modelo))
    assert r.valido, r.errores
    return r, predecir(modelo, r.variables)


def _aviso_registros(lote, paciente):
    r, pred = lote
    ctx = resumen_contexto_paciente(r.variables.loc[paciente], pred.loc[paciente], r.metadatos.loc[paciente])
    return next((a for a in ctx.avisos if a.codigo == "sin_complejidad"), None)


def test_aviso_individual_cambia_segun_la_cantidad_de_registros(lote):
    uno, tres, diecinueve = (_aviso_registros(lote, p) for p in ("P01", "P03", "P19"))
    assert all(a.nivel == "warning" for a in (uno, tres, diecinueve))
    assert "poco confiable" in uno.texto and "41 %" in uno.texto
    # La cifra de estancias casi vacías no se aplica a un formulario con 3 registros o más
    for aviso in (tres, diecinueve):
        assert "aproximado" in aviso.texto and "41 %" not in aviso.texto
    assert all("no significa que" in a.texto for a in (uno, tres, diecinueve))
    assert _aviso_registros(lote, "P20") is None


def test_el_limite_entre_los_dos_avisos_es_de_3_registros():
    assert "41 %" in texto_pocos_registros(2)
    assert "41 %" not in texto_pocos_registros(3)


def test_aviso_general_del_lote(lote):
    r, pred = lote
    resumen = resumen_lote_resultados(pred, r.metadatos)
    assert (resumen["pocos_registros"], resumen["sin_evolucion"]) == (3, 1)
    texto = texto_lote_pocos_registros(resumen)
    assert "3 de 4" in texto and "1 con menos de 3" in texto

    solo_completo = resumen_lote_resultados(pred.loc[["P20"]], r.metadatos.loc[["P20"]])
    assert texto_lote_pocos_registros(solo_completo) is None


def test_el_formulario_muestra_la_advertencia():
    app = AppTest.from_file(str(RAIZ / "app.py"), default_timeout=120).run()
    next(b for b in app.button if b.label == "Ir al predictor").click().run()
    assert not app.exception
    assert AVISO_FORMULARIO in [w.value for w in app.warning]


def test_cada_limitacion_tiene_titulo():
    assert len(LIMITACIONES) == len(_TITULOS_LIMITACIONES)
