"""Cifras de evaluación, rangos clínicos de referencia y textos base del proyecto."""

METRICAS_PRUEBA = [
    ("ROC-AUC", "0,835", "Capacidad para distinguir entre pacientes que fallecen y quienes sobreviven (0,50 equivale al azar)."),
    ("AUPRC", "0,494", "Área precisión-sensibilidad: detecta fallecimientos 3,7 veces mejor que el azar (0,132)."),
    ("Sensibilidad (Recall)", "0,714", "Activa alerta en 299 de cada 419 pacientes que fallecen."),
    ("Especificidad", "0,797", "Evita la alerta en 80 de cada 100 sobrevivientes."),
    ("Precisión", "0,349", "De cada 3 alertas emitidas, 1 corresponde a un fallecimiento."),
    ("Puntaje de Brier", "0,089", "Error cuadrático de las probabilidades calibradas (0,115 sería asignar siempre 13,2 %)."),
]

NIVELES_PRUEBA = [
    ("Bajo (< 10 %)", "61", "3,8 %", "17 %"),
    ("Medio (10–30 %)", "28", "18,5 %", "39 %"),
    ("Alto (≥ 30 %)", "11", "51,1 %", "44 %"),
]

# Importancia por permutación (caída en AUPRC en el conjunto de validación)
IMPORTANCIA = [
    ("gcs_ultimo", 0.1168), ("age", 0.0435), ("resp_rate_mean", 0.0172), ("temperature_mean", 0.0101),
    ("gcs_mean", 0.0091), ("shock_index_ult12_max", 0.0069), ("spo2_higuchi_fd", 0.0062),
    ("temperature_ult12_min", 0.0057), ("spo2_ult12_mean", 0.0055), ("temperature_min", 0.0052),
    ("systolic_bp_ult12_min", 0.0050), ("heart_rate_ult12_min", 0.0047), ("ph_min", 0.0033),
    ("gcs_std", 0.0031), ("ph_mean", 0.0029),
]

# Variables mostradas en el detalle individual junto con un rango fisiológico orientativo de UCI.
# (descripción, rango normal (min, max) o None, unidad)
VARIABLES_DETALLE = {
    "gcs_ultimo": ("Último Glasgow (nivel de conciencia)", (13, 15), "puntos"),
    "age": ("Edad", None, "años"),
    "resp_rate_mean": ("Frecuencia respiratoria media", (12, 20), "resp/min"),
    "temperature_mean": ("Temperatura media", (36.0, 37.8), "°C"),
    "gcs_mean": ("Glasgow promedio", (13, 15), "puntos"),
    "shock_index_ult12_max": ("Índice de shock máximo (últimas 12 h)", (0.5, 0.9), ""),
    "spo2_ult12_mean": ("Saturación de oxígeno media (últimas 12 h)", (94, 100), "%"),
    "temperature_min": ("Temperatura mínima", (36.0, 37.8), "°C"),
    "systolic_bp_ult12_min": ("Presión sistólica mínima (últimas 12 h)", (90, 140), "mmHg"),
    "heart_rate_ult12_min": ("Frecuencia cardíaca mínima (últimas 12 h)", (60, 100), "lpm"),
    "ph_min": ("pH mínimo", (7.35, 7.45), ""),
}

# Composición de las 158 características derivadas a partir de las series horarias
GRUPOS_158_VARIABLES = [
    ("Demográficas", 3, "Edad, género y peso registrados al ingreso."),
    ("Agregados en 48 horas", 44, "Promedio, mínimo, máximo y desviación estándar de 10 señales clínicas y del índice de shock (FC/PAS)."),
    ("Ventana de últimas 12 h y evolución", 32, "Promedio, mínimo y máximo entre las horas 36 y 48, más el cambio frente a las primeras 12 horas en 8 señales."),
    ("Último registro neurológico", 1, "Última medición válida de la escala de coma de Glasgow dentro de las 48 horas."),
    ("Complejidad y variabilidad temporal", 70, "10 métricas de regularidad y dinámica no lineal en 7 señales continuas (requieren al menos 20 registros)."),
    ("Cobertura y datos faltantes", 8, "Cantidad de registros en 48 horas (escala logarítmica) y 7 indicadores de ausencia de medición."),
]

AVISO = (
    "Proyecto académico (Universidad del Cauca, Inteligencia de Datos). No es un dispositivo médico ni debe "
    "utilizarse para tomar decisiones sobre pacientes reales: no cuenta con validación clínica externa ni pruebas "
    "en otros hospitales."
)

AVISO_FORMULARIO = (
    "Con pocas horas, el resultado es aproximado. En una simulación con pacientes de prueba, 1 de cada 5 cambió "
    "de nivel de riesgo al usar solo las 5 horas guía en lugar de su CSV completo. Con 24 horas cambió 1 de cada 8 "
    "y recibió alerta el 69 % de los fallecidos, frente al 77 % con el CSV completo. Para obtener el resultado más "
    "fiel, cargue un CSV con todas las mediciones."
)

LIMITACIONES = [
    "Se entrenó con datos de un solo centro hospitalario (MIMIC-III) y no se ha probado con pacientes de otras instituciones.",
    "Con el umbral de alerta, aproximadamente 2 de cada 3 alertas corresponden a pacientes que sobreviven.",
    "Clasifica en riesgo bajo al 17 % de los fallecidos, cuyos registros en las primeras 48 horas se asemejaban a los de sobrevivientes.",
    "Depende en gran medida de la escala de Glasgow: sin ella, su capacidad de detección cae casi a la mitad (AUPRC de 0,596 frente a 0,329).",
    "Los cortes de riesgo (10 % y 30 %) y el umbral de alerta (14,2 %) son propuestas académicas del equipo y no fueron consensuados con personal clínico.",
    "La sensibilidad objetivo del 70 % se alcanza en el límite (71,4 % en prueba): en otras cohortes podría oscilar entre 67 % y 75 %.",
    "Es poco confiable con muy pocos datos: con menos de 20 registros recibió alerta el 39 % de los fallecidos (26 de 66), frente al 77 % con 20 o más (273 de 353). Casi todas esas estancias tenían un solo registro.",
    "Ingresar pocas horas en el formulario da un resultado aproximado: en una simulación con las 5 horas guía, 1 de cada 5 pacientes cambió de nivel de riesgo frente a su CSV completo.",
]
