"""Los controles automáticos dan VERDE con la versión de referencia y ROJO ante fallas provocadas."""
import json
import shutil

import numpy as np
import pandas as pd
import pytest

import monitoreo.verificar_despliegue as vd
from monitoreo.psi import MIN_PACIENTES, construir_referencia, evaluar_lote
from monitoreo.resumen_markdown import resumen


def _estados(resultado):
    return {c["codigo"]: c["estado"] for c in resultado["controles"]}


def test_la_version_de_referencia_da_verde():
    resultado = vd.verificar()
    assert resultado["estado"] == "VERDE", resultado["controles"]
    assert set(_estados(resultado)) == {"C1", "C2", "C3", "C4", "C5", "C6", "C7"}


def test_un_umbral_cambiado_da_rojo(monkeypatch):
    import src.modelo
    monkeypatch.setattr(src.modelo, "UMBRAL_ALERTA", 0.20)
    estados = _estados(vd.verificar())
    assert estados["C3"] == "ROJO"


def test_un_modelo_alterado_da_rojo_y_no_se_carga(tmp_path, monkeypatch):
    copia = tmp_path / "modelo.joblib"
    shutil.copy(vd.MODELO, copia)
    with open(copia, "ab") as f:
        f.write(b"\0")
    monkeypatch.setattr(vd, "MODELO", copia)
    estados = _estados(vd.verificar())
    assert estados["C1"] == "ROJO"
    assert all(estados[c] == "ROJO" for c in ("C4", "C5", "C6", "C7"))


def test_una_probabilidad_distinta_da_rojo(tmp_path, monkeypatch):
    ref = json.loads(vd.REFERENCIA.read_text(encoding="utf-8"))
    ref["ejemplos"]["probabilidades"]["SINT-03"] += 0.001
    otra = tmp_path / "referencia.json"
    otra.write_text(json.dumps(ref), encoding="utf-8")
    monkeypatch.setattr(vd, "REFERENCIA", otra)
    resultado = vd.verificar()
    assert _estados(resultado)["C7"] == "ROJO" and "SINT-03" in resultado["controles"][-1]["detalle"]


def _lote_sintetico(rng, n, sin_glasgow=False):
    X = pd.DataFrame({
        "gcs_ultimo": rng.integers(3, 16, n).astype(float),
        "age": rng.normal(65, 15, n),
        "resp_rate_mean": rng.normal(19, 4, n),
        "temperature_mean": rng.normal(37, 0.6, n),
        "spo2_ult12_mean": rng.normal(97, 2, n),
        "systolic_bp_ult12_min": rng.normal(100, 15, n),
        "n_registros_log": np.log1p(np.where(rng.random(n) < 0.16, 1, 70)),
    })
    X.loc[rng.random(n) < 0.46, "gcs_ultimo"] = np.nan
    if sin_glasgow:
        X["gcs_ultimo"] = np.nan
    X["falta_gcs"] = X["gcs_ultimo"].isna().astype(int)
    p = rng.beta(1, 6, n)
    pred = pd.DataFrame({"probabilidad": p, "alerta": p >= 0.142,
                         "nivel_riesgo": np.select([p < 0.10, p < 0.30], ["Bajo", "Medio"], "Alto")})
    return X, pred


def test_psi_no_evalua_lotes_pequenos_y_detecta_que_falte_glasgow():
    rng = np.random.default_rng(1)
    X_ref, pred_ref = _lote_sintetico(rng, 5000)
    ref = construir_referencia(X_ref, pred_ref["probabilidad"])
    with pytest.raises(ValueError, match="al menos"):
        evaluar_lote(*_lote_sintetico(rng, MIN_PACIENTES - 1), ref)
    normal = evaluar_lote(*_lote_sintetico(rng, 1000), ref)
    assert all(f["estado"] == "VERDE" for f in normal["indicadores"] if f["indicador"].startswith("PSI"))
    sin_gcs = evaluar_lote(*_lote_sintetico(rng, 1000, sin_glasgow=True), ref)
    psi_gcs = next(f for f in sin_gcs["indicadores"] if f["indicador"] == "PSI de gcs_ultimo")
    assert psi_gcs["estado"] == "ROJO" and sin_gcs["estado"] == "ROJO"


def test_un_indicador_fuera_dos_veces_seguidas_pasa_a_rojo():
    rng = np.random.default_rng(2)
    X_ref, pred_ref = _lote_sintetico(rng, 5000)
    ref = construir_referencia(X_ref, pred_ref["probabilidad"])
    X, pred = _lote_sintetico(rng, 1000)
    pred["alerta"] = True
    primera = evaluar_lote(X, pred, ref)
    segunda = evaluar_lote(X, pred, ref, fuera_antes={"Pacientes con alerta"})
    estado = lambda r: next(f["estado"] for f in r["indicadores"] if f["indicador"] == "Pacientes con alerta")
    assert (estado(primera), estado(segunda)) == ("AMARILLO", "ROJO")


def test_resumen_marca_rojo_si_falta_un_resultado(tmp_path):
    bien = tmp_path / "controles.json"
    bien.write_text(json.dumps({"estado": "VERDE", "controles": [
        {"codigo": "C1", "control": "Huella", "estado": "VERDE", "detalle": "ok"}]}), encoding="utf-8")
    assert resumen([bien])[0] == "VERDE"
    estado, texto = resumen([bien, tmp_path / "app.json"])
    assert estado == "ROJO" and "app.json" in texto


def test_resumen_avisa_si_fallo_una_instalacion(tmp_path, monkeypatch):
    monkeypatch.setenv("INSTALACION_LIBRERIAS", "success")
    monkeypatch.setenv("INSTALACION_NAVEGADOR", "failure")
    bien = tmp_path / "controles.json"
    bien.write_text(json.dumps({"estado": "VERDE", "controles": []}), encoding="utf-8")
    estado, texto = resumen([bien])
    assert estado == "ROJO" and "navegador" in texto


def test_monitoreo_programado_no_deja_fallas_sin_aviso():
    yaml = pytest.importorskip("yaml")
    pasos = yaml.safe_load((vd.RAIZ / ".github" / "workflows" / "monitoreo-programado.yml").read_text(encoding="utf-8"))["jobs"]["revisar"]
    assert pasos["runs-on"] == "ubuntu-24.04"
    por_nombre = {p.get("name", ""): p for p in pasos["steps"]}
    for nombre in ("Resumen", "Anotar en la bitácora", "Abrir o actualizar el incidente",
                   "Marcar la ejecución como fallida si algo salió ROJO"):
        assert por_nombre[nombre]["if"].startswith("always()"), nombre
    for nombre in ("Instalar las librerías fijas", "Instalar el navegador para C8"):
        assert por_nombre[nombre].get("continue-on-error") is True, nombre


@pytest.mark.parametrize("nombre", ["control-cambios.yml", "monitoreo-programado.yml"])
def test_los_workflows_son_yaml_valido(nombre):
    yaml = pytest.importorskip("yaml")
    flujo = yaml.safe_load((vd.RAIZ / ".github" / "workflows" / nombre).read_text(encoding="utf-8"))
    disparadores = flujo[True] if True in flujo else flujo["on"]  # PyYAML lee la clave «on» como True
    assert disparadores
    assert flujo["jobs"]


def test_el_bloqueo_de_github_actions_coincide_con_requirements():
    """requisitos-ci.txt debe tener las mismas versiones que requirements.txt, con huella para cada librería."""
    import re

    patron = re.compile(r"^([A-Za-z0-9_.-]+)==([0-9][0-9A-Za-z.+!-]*)", re.M)

    def normalizar(nombre):
        return nombre.lower().replace("_", "-")

    fijadas = {normalizar(k): v for k, v in patron.findall((vd.RAIZ / "requirements.txt").read_text(encoding="utf-8"))}
    bloqueo = (vd.RAIZ / "monitoreo" / "requisitos-ci.txt").read_text(encoding="utf-8")
    en_bloqueo = {normalizar(k): v for k, v in patron.findall(bloqueo)}
    distintas = {k: (v, en_bloqueo.get(k)) for k, v in fijadas.items() if en_bloqueo.get(k) != v}
    assert not distintas, f"Regenerar monitoreo/requisitos-ci.txt (ver requisitos-ci.in): {distintas}"
    assert len(fijadas) == 11
    assert bloqueo.count("--hash=sha256:") >= len(en_bloqueo)
