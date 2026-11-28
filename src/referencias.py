"""Cifras y textos de referencia tomados de los reportes de las Fases 4 y 5 (grupo de prueba: 3.171 estancias)."""

METRICAS_PRUEBA = [
    ("ROC-AUC", "0,835", "Distingue entre pacientes que fallecen y que sobreviven (0,50 sería azar)."),
    ("AUPRC", "0,494", "Encuentra a los fallecidos 3,7 veces mejor que el azar (0,132)."),
    ("Recall", "0,714", "Da alerta a 299 de cada 419 pacientes que fallecen."),
    ("Especificidad", "0,797", "No da alerta a 80 de cada 100 sobrevivientes."),
    ("Precisión", "0,349", "De cada 3 alertas, 1 corresponde a un paciente que fallece."),
    ("Brier score", "0,089", "Error de las probabilidades (0,115 si a todos se les diera la mortalidad general)."),
]

NIVELES_PRUEBA = [
    ("Bajo (< 10 %)", "61", "3,8 %", "17 %"),
    ("Medio (10–30 %)", "28", "18,5 %", "39 %"),
    ("Alto (≥ 30 %)", "11", "51,1 %", "44 %"),
]

# Importancia por permutación (caída del AUPRC en validación, Fase 4)
IMPORTANCIA = [
    ("gcs_ultimo", 0.1168), ("age", 0.0435), ("resp_rate_mean", 0.0172), ("temperature_mean", 0.0101),
    ("gcs_mean", 0.0091), ("shock_index_ult12_max", 0.0069), ("spo2_higuchi_fd", 0.0062),
    ("temperature_ult12_min", 0.0057), ("spo2_ult12_mean", 0.0055), ("temperature_min", 0.0052),
    ("systolic_bp_ult12_min", 0.0050), ("heart_rate_ult12_min", 0.0047), ("ph_min", 0.0033),
    ("gcs_std", 0.0031), ("ph_mean", 0.0029),
]

# Variables que se muestran en el detalle del paciente, con un rango de referencia clínico general.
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
    "heart_rate_ult12_min": ("Frecuencia cardiaca mínima (últimas 12 h)", (60, 100), "lpm"),
    "ph_min": ("pH mínimo", (7.35, 7.45), ""),
}

AVISO = ("Proyecto académico (Universidad del Cauca, Inteligencia de Datos). No es un dispositivo médico ni debe "
         "usarse para tomar decisiones sobre pacientes reales: no tiene validación clínica ni pruebas en otros hospitales.")

LIMITACIONES = [
    "Se entrenó con datos de un solo hospital (MIMIC-III) y no se ha probado con pacientes de otras instituciones.",
    "Da muchas falsas alarmas: con el umbral de alerta, 2 de cada 3 alertas son de pacientes que sobreviven.",
    "Deja en riesgo bajo al 17 % de los fallecidos, que en sus primeras 48 horas se veían igual que los sobrevivientes.",
    "Depende mucho de la escala de Glasgow: sin ella, su capacidad para encontrar fallecidos cae a casi la mitad "
    "(AUPRC de 0,596 con Glasgow y 0,329 sin él).",
    "Los cortes de riesgo (10 % y 30 %) y el umbral de alerta son propuestas del equipo y no fueron acordados con "
    "personal clínico.",
    "La meta de detectar al menos 70 de cada 100 fallecidos se cumple en el límite: con otros pacientes podría "
    "quedar entre 67 y 75.",
]
