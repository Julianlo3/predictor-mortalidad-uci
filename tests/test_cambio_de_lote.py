"""Al evaluar un lote nuevo, la barra lateral y el selector no deben conservar datos del lote anterior."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

RAIZ = Path(__file__).resolve().parents[1]


def _boton(app, etiqueta):
    return next(b for b in app.button if b.label == etiqueta)


def _selector_detalle(app):
    return next(s for s in app.selectbox if s.label == "Inspeccionar paciente en detalle")


def _texto_barra_lateral(app) -> str:
    return " ".join(str(e.proto) for e in app.sidebar if e.type in ("html", "markdown"))


@pytest.fixture
def app_con_paciente_manual():
    app = AppTest.from_file(str(RAIZ / "app.py"), default_timeout=120).run()
    _boton(app, "Ir al predictor").click().run()
    _boton(app, "Cargar paciente de ejemplo").click().run()
    _boton(app, "Calcular riesgo").click().run()
    assert not app.exception
    assert len(app.session_state["pred"]) == 1
    return app


def test_el_lote_nuevo_reemplaza_al_paciente_manual(app_con_paciente_manual):
    app = app_con_paciente_manual
    assert "(ejemplo)" in _selector_detalle(app).options[0]
    clave_anterior = _selector_detalle(app).key

    app.session_state["pred_modo"] = "Archivo CSV"
    app.run()
    _boton(app, "Cargar pacientes de ejemplo").click().run()
    assert not app.exception
    assert len(app.session_state["pred"]) == 12

    barra = _texto_barra_lateral(app)
    assert "12 pacientes" in barra and "1 paciente<" not in barra

    selector = _selector_detalle(app)
    assert selector.key != clave_anterior, "el selector debe empezar de nuevo en cada lote"
    assert len(selector.options) == 12
    assert not any("(ejemplo)" in o for o in selector.options)
    assert str(app.session_state["pred"].index[selector.value]) == "SINT-06"
