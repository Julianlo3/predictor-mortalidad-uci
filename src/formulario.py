"""Formulario para evaluar a un solo paciente con valores resumidos de sus primeras 48 horas.

Lo que el usuario no puede escribir a mano se completa así:
- Índice de shock (frecuencia cardiaca / presión sistólica): se aproxima con los valores de frecuencia y presión.
- 70 medidas de complejidad (antropy): quedan como faltantes, porque necesitan la serie completa.
- Cambio frente a las primeras 12 h: se calcula con el promedio de las primeras y de las últimas 12 h.
- Indicadores de dato faltante: se marcan solos según los campos vacíos.

Con el grupo de prueba real medimos el efecto de completar así las variables: el AUPRC pasa de 0,494 a 0,479 y en
1 de cada 10 pacientes cambia el nivel de riesgo frente al cálculo con las series completas.
"""
import numpy as np
import pandas as pd

N_REGISTROS_TIPICO = 71  # mediana de registros por estancia en el dataset (Fase 1)

DEMOGRAFICOS = {
    "age": ("Edad", "años", (15.0, 100.0), "Edad del paciente al ingresar a la UCI."),
    "weight": ("Peso", "kg", (15.0, 400.0), "Peso registrado durante la estancia. Opcional."),
    "n_registros": ("Número de registros en 48 h", "", (1.0, 3000.0),
                    "Cuántas veces se registró algún dato del paciente en sus primeras 48 horas. Si no lo sabe, deje "
                    f"{N_REGISTROS_TIPICO}, que es lo típico en el dataset."),
}

# variable: (nombre, unidad, rango posible, descripción, ¿tiene ventanas de 12 h?)
SENALES = {
    "heart_rate": ("Frecuencia cardiaca", "lpm", (20.0, 250.0), "Latidos del corazón por minuto.", True),
    "systolic_bp": ("Presión sistólica", "mmHg", (40.0, 300.0), "Presión arterial máxima, cuando el corazón late.", True),
    "diastolic_bp": ("Presión diastólica", "mmHg", (20.0, 200.0), "Presión arterial mínima, entre latidos.", True),
    "mean_bp": ("Presión arterial media", "mmHg", (30.0, 220.0),
                "Presión promedio durante un latido; indica cuánta sangre llega a los órganos.", True),
    "resp_rate": ("Frecuencia respiratoria", "resp/min", (4.0, 80.0), "Respiraciones por minuto.", True),
    "temperature": ("Temperatura", "°C", (25.0, 45.0), "Temperatura corporal.", True),
    "spo2": ("Saturación de oxígeno (SpO₂)", "%", (30.0, 100.0),
             "Porcentaje de oxígeno en la sangre, medido con el oxímetro.", True),
    "glucose": ("Glucosa", "mg/dL", (10.0, 1000.0), "Nivel de azúcar en la sangre.", False),
    "ph": ("pH de la sangre", "", (6.5, 7.8), "Acidez de la sangre; lo normal está entre 7,35 y 7,45.", False),
    "gcs": ("Escala de Glasgow", "puntos", (3.0, 15.0),
            "Nivel de conciencia: 15 es normal y 3 es sin respuesta. Es la variable que más pesa en el modelo.", False),
}

CAMPOS = {
    "mean": ("Promedio", "Promedio de todas las mediciones de las primeras 48 horas."),
    "min": ("Mínimo", "Valor más bajo registrado en las primeras 48 horas."),
    "max": ("Máximo", "Valor más alto registrado en las primeras 48 horas."),
    "std": ("Desv. estándar", "Desviación estándar: cuánto variaron las mediciones (0 si hubo una sola). Opcional: "
                              "si la deja vacía, el modelo la toma como dato faltante."),
    "primeras12_mean": ("Prom. 0–12 h", "Promedio de las mediciones de las primeras 12 horas (hora 0 a 12). Con este "
                                        "valor y el de las últimas 12 h se calcula cuánto cambió el paciente."),
    "ult12_mean": ("Prom. 36–48 h", "Promedio de las mediciones de las últimas 12 horas (hora 36 a 48)."),
    "ult12_min": ("Mín. 36–48 h", "Valor más bajo de las últimas 12 horas (hora 36 a 48). Opcional."),
    "ult12_max": ("Máx. 36–48 h", "Valor más alto de las últimas 12 horas (hora 36 a 48). Opcional."),
    "ultimo": ("Último valor", "El último valor registrado dentro de las 48 horas."),
}


def campos_de(senal: str) -> list[str]:
    if senal == "gcs":
        return ["mean", "min", "max", "std", "ultimo"]
    base = ["mean", "min", "max", "std"]
    return base + (["primeras12_mean", "ult12_mean", "ult12_min", "ult12_max"] if SENALES[senal][4] else [])


def validar_formulario(valores: dict) -> list[str]:
    """Errores de coherencia en lo que escribió el usuario."""
    errores = []
    if valores.get("age") is None:
        errores.append("La edad es obligatoria.")
    if valores.get("gender") not in (1, 2):
        errores.append("Seleccione el género.")
    for s, (nombre, *_rest) in SENALES.items():
        v = {c: valores.get(f"{s}_{c}") for c in campos_de(s)}
        mn, me, mx = v["min"], v["mean"], v["max"]
        if mn is not None and mx is not None and mn > mx:
            errores.append(f"{nombre}: el mínimo es mayor que el máximo.")
        if me is not None and ((mn is not None and me < mn) or (mx is not None and me > mx)):
            errores.append(f"{nombre}: el promedio debe estar entre el mínimo y el máximo.")
        if v.get("ult12_min") is not None and v.get("ult12_max") is not None and v["ult12_min"] > v["ult12_max"]:
            errores.append(f"{nombre}: en las últimas 12 h, el mínimo es mayor que el máximo.")
        if v.get("ultimo") is not None and mn is not None and mx is not None and not (mn <= v["ultimo"] <= mx):
            errores.append(f"{nombre}: el último valor debe estar entre el mínimo y el máximo.")
    return errores


def variables_desde_formulario(valores: dict, columnas_modelo: list[str]) -> pd.DataFrame:
    """Convierte lo escrito en el formulario en una fila con las 158 variables del modelo."""
    g = lambda k: np.nan if valores.get(k) is None else float(valores[k])  # noqa: E731
    fila = {c: np.nan for c in columnas_modelo}
    fila["age"] = g("age")
    fila["weight"] = g("weight")
    fila["gender_2"] = 1.0 if valores.get("gender") == 2 else 0.0
    n = valores.get("n_registros") or N_REGISTROS_TIPICO
    fila["n_registros_log"] = float(np.log1p(n))

    for s in SENALES:
        for est in ("mean", "min", "max", "std"):
            fila[f"{s}_{est}"] = g(f"{s}_{est}")
        if SENALES[s][4]:
            for est in ("mean", "min", "max"):
                fila[f"{s}_ult12_{est}"] = g(f"{s}_ult12_{est}")
            fila[f"{s}_cambio"] = g(f"{s}_ult12_mean") - g(f"{s}_primeras12_mean")
    fila["gcs_ultimo"] = g("gcs_ultimo")
    # Una sola medición: la desviación es 0, como en la Fase 3
    for s in SENALES:
        if np.isnan(fila[f"{s}_std"]) and not np.isnan(fila[f"{s}_mean"]) and fila[f"{s}_min"] == fila[f"{s}_max"]:
            fila[f"{s}_std"] = 0.0

    # Índice de shock aproximado con frecuencia cardiaca y presión sistólica
    hr, sb = "heart_rate", "systolic_bp"
    div = lambda a, b: a / b if (not np.isnan(a) and not np.isnan(b) and b > 0) else np.nan  # noqa: E731
    fila["shock_index_mean"] = div(fila[f"{hr}_mean"], fila[f"{sb}_mean"])
    fila["shock_index_min"] = div(fila[f"{hr}_min"], fila[f"{sb}_max"])
    fila["shock_index_max"] = div(fila[f"{hr}_max"], fila[f"{sb}_min"])
    fila["shock_index_ult12_mean"] = div(fila[f"{hr}_ult12_mean"], fila[f"{sb}_ult12_mean"])
    fila["shock_index_ult12_min"] = div(fila[f"{hr}_ult12_min"], fila[f"{sb}_ult12_max"])
    fila["shock_index_ult12_max"] = div(fila[f"{hr}_ult12_max"], fila[f"{sb}_ult12_min"])
    fila["shock_index_cambio"] = fila["shock_index_ult12_mean"] - div(g(f"{hr}_primeras12_mean"),
                                                                      g(f"{sb}_primeras12_mean"))

    # Indicadores de dato faltante (mismas reglas de la Fase 3)
    fila["falta_ph"] = float(np.isnan(fila["ph_mean"]))
    fila["falta_gcs"] = float(np.isnan(fila["gcs_min"]))
    fila["falta_peso"] = float(np.isnan(fila["weight"]))
    fila["falta_temperatura"] = float(np.isnan(fila["temperature_mean"]))
    fila["falta_glucosa"] = float(np.isnan(fila["glucose_mean"]))
    fila["falta_signos_vitales"] = float(np.isnan(fila["heart_rate_mean"]))
    fila["falta_ult12"] = float(np.isnan(fila["heart_rate_ult12_mean"]))

    return pd.DataFrame([fila], columns=columnas_modelo,
                        index=pd.Index([valores.get("id_paciente") or "Paciente del formulario"], name="id_paciente"))
