"""Indicadores de los datos de entrada por lote (plan de monitoreo, sección 4).

Solo sirve si un hospital autoriza guardar los datos: la aplicación publicada no guarda nada.

1. construir_referencia: se ejecuta una sola vez, con los datos de la Fase 3, y guarda cómo se distribuyen
   7 variables clave (entrenamiento) y las probabilidades (validación). El archivo resultante sale de MIMIC-III:
   está en .gitignore y no debe subirse a un repositorio público.
2. evaluar_lote: compara un lote de al menos 500 pacientes nuevos con esa referencia y da un semáforo por indicador.

El PSI usa 10 grupos por deciles más un grupo para los datos faltantes, igual que el análisis con que se fijaron los
límites del plan. Por eso no se debe cambiar la forma de calcularlo sin recalcular esos límites.

Uso, desde la raíz del repositorio:
    python monitoreo/psi.py construir --x-entrenamiento X_train_sin_imputar.csv --x-validacion X_val_sin_imputar.csv
    python monitoreo/psi.py evaluar --series lote.csv
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

ARCHIVO_REFERENCIA = RAIZ / "monitoreo" / "referencia_datos.json"
VARIABLES_CLAVE = ("gcs_ultimo", "age", "resp_rate_mean", "temperature_mean", "spo2_ult12_mean",
                   "systolic_bp_ult12_min", "n_registros_log")
MIN_PACIENTES = 500
PSI_AMARILLO, PSI_ROJO = 0.10, 0.25
# Rangos normales para 500 pacientes (plan de monitoreo, Tabla 4)
RANGOS = {
    "Pacientes con alerta": (0.24, 0.31),
    "Pacientes en riesgo alto": (0.09, 0.14),
    "Pacientes sin Glasgow": (0.41, 0.50),
    "Pacientes con menos de 20 registros": (0.13, 0.19),
}


def _cortes(valores, grupos=10):
    v = np.asarray(valores, dtype=float)
    v = v[~np.isnan(v)]
    if v.size == 0:
        return []
    return np.unique(np.quantile(v, np.linspace(0, 1, grupos + 1)[1:-1])).tolist()


def _proporciones(valores, cortes):
    """Proporción en cada grupo, con el grupo de faltantes al final y un suavizado de 0,5 para no dividir por 0."""
    a = np.asarray(valores, dtype=float)
    medidos = a[~np.isnan(a)]
    cuenta = np.bincount(np.searchsorted(np.asarray(cortes), medidos, side="right"), minlength=len(cortes) + 1)
    cuenta = np.append(cuenta, np.isnan(a).sum()).astype(float)
    return (cuenta + 0.5) / (len(a) + 0.5 * (len(cortes) + 2))


def psi(prop_referencia, prop_lote):
    e, a = np.asarray(prop_referencia, float), np.asarray(prop_lote, float)
    return float(((a - e) * np.log(a / e)).sum())


def construir_referencia(X_entrenamiento: pd.DataFrame, prob_validacion) -> dict:
    ref = {"min_pacientes": MIN_PACIENTES, "variables": {}}
    for v in VARIABLES_CLAVE:
        cortes = _cortes(X_entrenamiento[v])
        ref["variables"][v] = {"cortes": cortes, "proporciones": _proporciones(X_entrenamiento[v], cortes).tolist()}
    cortes = _cortes(prob_validacion)
    ref["probabilidad"] = {"cortes": cortes, "proporciones": _proporciones(prob_validacion, cortes).tolist()}
    return ref


def _semaforo_psi(valor):
    return "VERDE" if valor < PSI_AMARILLO else ("AMARILLO" if valor <= PSI_ROJO else "ROJO")


def evaluar_lote(X: pd.DataFrame, pred: pd.DataFrame, referencia: dict, fuera_antes: set | None = None) -> dict:
    """Indicadores de la Tabla 4 del plan. fuera_antes: indicadores que ya estaban fuera de rango en la revisión anterior."""
    n = len(X)
    minimo = referencia.get("min_pacientes", MIN_PACIENTES)
    if n < minimo:
        raise ValueError(f"El lote tiene {n} pacientes; se necesitan al menos {minimo}. Con menos, "
                         "el indicador cambia mucho solo por azar y daría falsas alarmas.")
    fuera_antes = fuera_antes or set()
    filas = []
    r = referencia["probabilidad"]
    valor = psi(r["proporciones"], _proporciones(pred["probabilidad"], r["cortes"]))
    filas.append({"indicador": "PSI de las probabilidades", "valor": round(valor, 3), "estado": _semaforo_psi(valor)})
    for v, r in referencia["variables"].items():
        valor = psi(r["proporciones"], _proporciones(X[v], r["cortes"]))
        filas.append({"indicador": f"PSI de {v}", "valor": round(valor, 3), "estado": _semaforo_psi(valor)})
    tasas = {
        "Pacientes con alerta": pred["alerta"].astype(bool).mean(),
        "Pacientes en riesgo alto": (pred["nivel_riesgo"] == "Alto").mean(),
        "Pacientes sin Glasgow": (X["falta_gcs"] == 1).mean(),
        "Pacientes con menos de 20 registros": (np.expm1(X["n_registros_log"]).round() < 20).mean(),
    }
    for nombre, valor in tasas.items():
        bajo, alto = RANGOS[nombre]
        dentro = bajo <= valor <= alto
        estado = "VERDE" if dentro else ("ROJO" if nombre in fuera_antes else "AMARILLO")
        filas.append({"indicador": nombre, "valor": round(float(valor), 3), "rango": [bajo, alto], "estado": estado})
    estados = {f["estado"] for f in filas}
    general = "ROJO" if "ROJO" in estados else ("AMARILLO" if "AMARILLO" in estados else "VERDE")
    return {"pacientes": n, "estado": general, "indicadores": filas}


def _construir(args):
    from src.modelo import cargar_modelo, columnas_del_modelo

    modelo = cargar_modelo()
    columnas = columnas_del_modelo(modelo)
    X_ent = pd.read_csv(args.x_entrenamiento)
    X_val = pd.read_csv(args.x_validacion)
    ref = construir_referencia(X_ent, modelo.predict_proba(X_val[columnas])[:, 1])
    ARCHIVO_REFERENCIA.write_text(json.dumps(ref, indent=1), encoding="utf-8")
    print(f"Referencia guardada en {ARCHIVO_REFERENCIA} (no subirla al repositorio).")


def _evaluar(args):
    from src.modelo import cargar_modelo, columnas_del_modelo, predecir
    from src.series import procesar_series

    referencia = json.loads(ARCHIVO_REFERENCIA.read_text(encoding="utf-8"))
    modelo = cargar_modelo()
    r = procesar_series(pd.read_csv(args.series), columnas_del_modelo(modelo))
    if not r.valido:
        sys.exit("No se pudo procesar el lote: " + " ".join(r.errores))
    resultado = evaluar_lote(r.variables, predecir(modelo, r.variables), referencia, set(args.fuera_antes or []))
    for f in resultado["indicadores"]:
        print(f"{f['estado']:8} {f['indicador']}: {f['valor']}")
    print(f"\nResultado del lote ({resultado['pacientes']} pacientes): {resultado['estado']}")
    if args.json:
        Path(args.json).write_text(json.dumps(resultado, ensure_ascii=False, indent=2), encoding="utf-8")
    # Un amarillo no detiene nada: sin ningún cambio, cerca de 1 de cada 8 lotes de 500 tiene alguno por azar.
    sys.exit(1 if resultado["estado"] == "ROJO" else 0)


def main():
    p = argparse.ArgumentParser(description="Indicadores de los datos de entrada por lote.")
    sub = p.add_subparsers(dest="accion", required=True)
    c = sub.add_parser("construir", help="crear la referencia con los datos de la Fase 3 (una sola vez)")
    c.add_argument("--x-entrenamiento", required=True)
    c.add_argument("--x-validacion", required=True)
    e = sub.add_parser("evaluar", help="evaluar un lote de series por hora")
    e.add_argument("--series", required=True)
    e.add_argument("--fuera-antes", nargs="*", help="indicadores que ya estaban fuera de rango en la revisión anterior")
    e.add_argument("--json")
    args = p.parse_args()
    (_construir if args.accion == "construir" else _evaluar)(args)


if __name__ == "__main__":
    main()
