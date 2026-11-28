# Contexto de variables del dataset de entrenamiento

> Referencia de las 18 columnas del dataset original (MIMIC-III, primeras 48 horas en UCI) y su transformación exacta hacia las **158 variables** que consume `models/modelo_final_calibrado.joblib` (pipeline de la Fase 3 en `src/caracteristicas.py`).

---

## 1. Diccionario de variables del dataset original (18 columnas)

| Variable | Tipo | Descripción | Uso en el pipeline (Fase 3) |
|---|---|---|---|
| `icustay` | Numérica (ID) | Identificador único de la estancia en UCI; unidad de análisis del proyecto. | Agrupador por paciente/estancia (en la app también puede llegar como `id_paciente`). |
| `hours` | Numérica | Horas transcurridas desde el ingreso a la UCI (`0` a `48`). | Orden cronológico, ventanas (`<= 12 h` y `> 36 h`), último Glasgow y `n_registros_log`. |
| `day` | Numérica (entero) | Día de registro (`1` o `2`) derivado de horas. | **Descartada** antes de agregar (redundante con `hours`). |
| `age` | Numérica | Edad del paciente en años; **truncada en 90** (anonimización). | Demográfica directa (`age`, primer valor por estancia). |
| `gender` | Categórica | Código de género del paciente (`1` o `2`). | Se transforma en binaria `gender_2` (`1` si `gender == 2`, `0` en caso contrario). |
| `weight` | Numérica | Peso del paciente (kg). | Demográfica directa (`weight`, primer valor válido) + indicador `falta_peso`. |
| `height` | Numérica | Estatura del paciente (cm). | **Descartada** antes de agregar (no entra al modelo). |
| `heart rate` | Numérica | Frecuencia cardíaca (latidos/min). | Señal temporal completa + base de `shock_index` + `falta_signos_vitales` y `falta_ult12`. |
| `systolic BP` | Numérica | Presión arterial sistólica (mmHg). | Señal temporal completa + base de `shock_index`. |
| `diastolic BP` | Numérica | Presión arterial diastólica (mmHg). | Señal temporal completa. |
| `mean BP` | Numérica | Presión arterial media (mmHg). | Señal temporal completa. |
| `respiratory rate` | Numérica | Frecuencia respiratoria (resp/min). | Señal temporal completa. |
| `oxygen saturation` | Numérica | Saturación de oxígeno SpO₂ (%). | Señal temporal completa. |
| `temperature` | Numérica | Temperatura corporal (°C). | Señal temporal (agregados + ventanas 12 h, sin complejidad) + `falta_temperatura`. |
| `glasgow coma scale` | Numérica (ordinal) | Escala de coma de Glasgow (`3` a `15`). | Agregados globales + `gcs_ultimo` + `falta_gcs`. |
| `glucose` | Numérica | Nivel de glucosa en sangre (mg/dL). | Agregados globales (sin ventanas ni complejidad) + `falta_glucosa`. |
| `pH` | Numérica | pH sanguíneo. | Agregados globales (sin ventanas ni complejidad) + `falta_ph`. |
| `mortality` | Categórica (objetivo) | `0` = sobrevive, `1` = fallece. Constante dentro de cada estancia. | **Variable objetivo** (descartada en inferencia si viene incluida en el CSV). |

---

## 2. Reglas de limpieza aplicadas en la Fase 3 (`src/caracteristicas.py`)

Antes de calcular las agregaciones, sobre cada fila del dataset crudo se aplica:

1. **Descarte de columnas no usadas en inferencia:** `day`, `height`, `mortality` (si existen) y eliminación de filas duplicadas exactas.
2. **Coherencia de presión arterial:** si `systolic BP < diastolic BP`, ambas se reemplazan por `NaN`.
3. **Límites fisiológicos** (valores fuera de rango se convierten en `NaN`):

| Columna original | Rango válido |
|---|---|
| `heart rate` | `20` – `250` lpm |
| `systolic BP` | `40` – `300` mmHg |
| `diastolic BP` | `20` – `200` mmHg |
| `mean BP` | `30` – `220` mmHg |
| `respiratory rate` | `4` – `80` resp/min |
| `oxygen saturation` | `30` – `100` % |
| `temperature` | `25` – `45` °C |
| `glucose` | `10` – `1000` mg/dL |
| `pH` | `6.5` – `7.8` |
| `glasgow coma scale` | `3` – `15` |
| `weight` | `15` – `400` kg |

4. **Variable derivada por registro:** `shock_index = heart rate / systolic BP`.

---

## 3. Composición exacta de las 158 variables del modelo

| Grupo | Cantidad | Detalle |
|---|---:|---|
| **Demográficas** | 3 | `age`, `gender_2`, `weight` |
| **Agregados globales (0–48 h)** | 44 | `mean`, `min`, `max`, `std` de las 11 señales (`diastolic_bp`, `systolic_bp`, `mean_bp`, `heart_rate`, `resp_rate`, `temperature`, `glucose`, `ph`, `shock_index`, `gcs`, `spo2`). Si una señal tiene 1 sola medición, `std = 0.0`. |
| **Ventanas de 12 h y tendencia** | 32 | `ult12_mean`, `ult12_min`, `ult12_max` (`hours > 36`) y `cambio` (`ult12_mean - primeras12_mean`, donde `primeras12` es `hours <= 12`) para 8 señales: todas excepto `glucose`, `pH` y `gcs`. |
| **Último valor neurológico** | 1 | `gcs_ultimo` (última medición no nula de `glasgow coma scale` ordenada por `hours`). |
| **Complejidad no lineal (`antropy`)** | 70 | 10 medidas (`perm_ent`, `spec_ent`, `svd_ent`, `hjorth_mob`, `hjorth_comp`, `zerocross`, `petrosian_fd`, `katz_fd`, `higuchi_fd`, `dfa`) sobre 7 señales (`heart_rate`, `systolic_bp`, `diastolic_bp`, `mean_bp`, `resp_rate`, `spo2`, `shock_index`). Requiere ≥ 20 puntos y variación no nula (`ptp > 0`); si no, quedan en `NaN`. |
| **Indicadores de faltantes y conteo** | 8 | `n_registros_log` (`log1p(n_registros)`), `falta_ph`, `falta_gcs`, `falta_peso`, `falta_temperatura`, `falta_glucosa`, `falta_signos_vitales`, `falta_ult12`. |
| **Total** | **158** | Sin imputar ni escalar (`HistGradientBoostingClassifier` maneja `NaN` de forma nativa). |

---

## 4. Reglas definidas para la carga de datos (Fase 1)

- **Dos únicos modos de entrada:** Formulario manual (con tabla editable por hora) y Carga de archivo `.csv` (solo `.csv`, sin `.xlsx`). En ambos casos el usuario ingresa únicamente **variables clínicas originales por hora**, y la aplicación calcula automáticamente las 158 variables del modelo.
- **Anonimización de edad (`age` truncada en 90):** si un paciente ingresa con `age > 90`, la aplicación trunca automáticamente la edad a `90` (coherente con MIMIC-III) y muestra un aviso informativo.
- **Columnas del dataset original no usadas por el modelo (`day`, `height`, `mortality`):** si el CSV subido las incluye (por ejemplo, un extracto directo del dataset), la aplicación lo acepta sin error, las descarta antes del modelado y muestra un aviso explícito indicando que no se tendrán en cuenta.
- **Escala de Glasgow ordinal entera (`3` a `15`):** las mediciones individuales se ingresan como enteros (`3` a `15`); los promedios y desviaciones los calcula internamente el pipeline.
- **Identificador de estancia:** se aceptan `icustay`, `id_paciente` o `id` (si no viene en un CSV de series, todas las filas se agrupan como un único paciente con aviso).
