# Plan de implementación por fases — `predictor-mortalidad-uci`

> Hoja de ruta paso a paso para refactorizar, completar y validar la aplicación en Streamlit bajo el enfoque unificado de **variables clínicas originales por hora**.
> **Regla de trabajo:** no se avanza a la siguiente fase sin validar la actual. Al completar y validar cada fase se realiza un **commit** limpio en Git.

---

## Estado general

| Fase | Nombre | Estado | Commit |
|---|---|---|---|
| **Fase 0** | Documentación base, contexto del dataset y auditoría arquitectónica | ✅ Completada | `e76710e` |
| **Fase 1** | Refactor unificado de entrada (Formulario horario multipaciente + CSV original) | ✅ Completada | `cbb4fee` (`d4d30dd`) |
| **Fase 2** | Resultados, detalle del paciente y umbrales | ✅ Completada | `7b6b96d` (`8aac072`) |
| **Fase 3** | Explicabilidad por paciente (Combinada: SHAP + rangos clínicos UCI) | ✅ Completada | Commit Fase 3 |
| **Fase 4** | Exportación y reporte clínico (CSV / PDF) | 🔄 Siguiente | — |
| **Fase 5** | Validación integral, documentación final y despliegue | ⏳ Pendiente | — |

---

## Decisiones arquitectónicas cerradas (Fase 0 / Fase 1)

1. **Dos únicos modos de entrada**, ambos centrados exclusivamente en las **variables clínicas originales** (el sistema calcula las 158 variables del modelo automáticamente tras la carga):
   - **Ingreso manual (formulario):** multipaciente (guardar, agregar más, editar y eliminar), con datos demográficos arriba (`icustay`, `age`, `gender`, `weight`) + **tabla editable por hora** (`st.data_editor`, 5 filas guía vacías, mínimo 3 registros temporales distintos, encabezados claros en español, tooltips, guía clínica de rangos normales y nulos permitidos).
   - **Cargar archivo CSV:** archivo `.csv` con una fila por momento de registro en el formato exacto del dataset original (plantilla con las **18 columnas originales** encabezadas por `icustay`).
2. **Se eliminó el modo de carga de CSV de 158 variables ya calculadas** (junto con `src/validacion.py`, `data/plantilla_entrada.csv` y `data/ejemplo_pacientes_sinteticos.csv`).
3. **Formato de archivo admitido:** únicamente **`.csv`** (sin `.xlsx`).
4. **Edad mayor a 90 años (`age > 90`):** se **trunca automáticamente a `90`** (igual que en MIMIC-III) con aviso informativo.
5. **Columnas del dataset original no usadas por el modelo (`day`, `height`, `mortality` y otras extra):** se **aceptan sin error**, se descartan antes del modelado y se muestra un **aviso explícito** indicando que no se tendrán en cuenta.

---

## Fase 0 — Documentación base, contexto del dataset y auditoría (`e76710e`)
- [x] Crear `docs/contexto_variables.md` con las 18 variables originales, reglas de limpieza y mapeo a las 158 features.
- [x] Documentar en `docs/plan_fases.md` el enfoque unificado y la auditoría de falencias a corregir.
- [x] Validar Fase 0 y realizar commit (`e76710e`).

---

## Fase 1 — Refactor unificado de entrada (Formulario horario multipaciente + CSV original)
**Objetivo:** reconstruir toda la capa de entrada, pipeline y estructura modular de la interfaz alrededor del flujo único de variables originales por hora.

### Cambios completados y validados
- [x] Entorno `.venv` sincronizado con `requirements.txt` (`antropy==0.2.3`, `numba==0.68.1`, `llvmlite==0.50.0`) + `pytest`.
- [x] `src/caracteristicas.py`: corregido `_cargar_antropy()` fuera del `try/except` para no silenciar `ModuleNotFoundError`, conservando paridad exacta con Fase 3 V6.
- [x] `src/modelo.py`: incorporado chequeo interno de contrato `verificar_matriz_modelo()` (reemplazando `src/validacion.py`).
- [x] `src/series.py`:
  - `icustay` como columna principal (también acepta `id_paciente`, `id` o sin ID para 1 paciente) con normalización de flotantes (`282372.0 → 282372`).
  - `leer_csv_series()` detecta desalineación entre columnas del encabezado y filas del CSV.
  - Aviso explícito para `day`, `height`, `mortality` y otras columnas extra.
  - Truncamiento `age > 90 → 90` con aviso; rechazo de `age <= 0`, infinitos y archivos pre-agregados; aviso para `age < 15`.
  - Aviso antes de descartar `systolic BP < diastolic BP` y valores fuera de rango fisiológico.
- [x] `src/formulario.py`: reescrito desde cero con tabla horaria editable (5 filas guía, mínimo 3 momentos distintos, nulos permitidos, encabezados en español + guía clínica + enteros en Glasgow) y **gestión multipaciente** (agregar, listar, volver a editar, renombrar, eliminar y evaluar juntos).
- [x] `app.py` + `src/ui/` (`comunes.py`, `evaluar.py`, `detalle.py`, `sobre_modelo.py`): interfaz separada por módulos con los 2 modos unificados.
- [x] `data/` y `scripts/generar_ejemplos.py`: eliminados `src/validacion.py`, `data/plantilla_entrada.csv` y `data/ejemplo_pacientes_sinteticos.csv`; plantilla actualizada con las **18 columnas exactas del dataset original**.
- [x] `tests/test_app.py` y `tests/test_entradas.py`: **25/25 pruebas aprobadas**, incluyendo regresión exacta de las 12 probabilidades sintéticas.

### Elementos de Fase 2 adelantados durante este refactor
- [x] Selección segura por posición en `src/ui/detalle.py` (`pred.iloc[pos]`) para evitar caídas por índices duplicados.
- [x] Eliminación de avisos obsoletos de `shock_index` aproximado por formulario en `src/ui/detalle.py`.

---

## Fase 2 — Resultados, detalle del paciente y umbrales
**Objetivo:** pulir la vista de resultados y el detalle individual para dar trazabilidad clínica clara por paciente.

### Cambios completados y validados
- [x] `src/series.py` + `src/ui/comunes.py`: `ResultadoSeries.metadatos` con trazabilidad individual por `icustay` (registros válidos en 48 h deduplicados, ventana horaria `hora_min`–`hora_max`, edad original y banderas `> 90` / `< 15`, filas descartadas fuera de 0–48 h, conteo individual de presión invertida y valores fuera de rango fisiológico, señales clínicas medidas, `< 20` registros sin `antropy`, ausencia de Glasgow, ausencia de últimas 12 h y ausencia de signos vitales).
- [x] `src/detalle.py`: módulo puro (sin dependencia de Streamlit) para ordenamiento/filtrado de resultados, CSV limpio compatible (4 columnas), etiquetas de observaciones, selector ordenado por riesgo, resumen de contexto clínico individual (con fallback sin metadatos y distinción entre ausencia total de registros `> 36 h` vs. falta de FC en últimas 12 h) y tabla de variables clave en español.
- [x] `src/ui/evaluar.py`: métricas de lote con desglose de riesgo medio sin alerta (`10–14,2 %`), filtros rápidos (nivel de riesgo + «Solo con alerta»), columnas de contexto (`Registros (48 h)`, `Observaciones`) y descarga CSV completa compatible.
- [x] `src/ui/detalle.py`: selector ordenado de mayor a menor probabilidad, gráfico Plotly responsive sin solapamientos ni recortes en los extremos, tarjeta de contexto de datos (registros, ventana cubierta, variables clave) y avisos individuales específicos; preservada tabla estática legible en pantallas angostas.
- [x] `tests/test_detalle.py`: 15 pruebas nuevas cubriendo metadatos, casos límite (paciente muy incompleto, sin Glasgow, `< 20` registros, edad `> 90` y `< 15`, paciente omitido por `> 48 h`, falta parcial de FC en últimas 12 h), filtros, CSV, estilos y gráfico Plotly (**40/40 pruebas aprobadas**).

**Criterio de validación:** pruebas automatizadas en verde (40/40) y verificación del arranque en Streamlit → **commit de Fase 2**.

---

## Fase 3 — Explicabilidad por paciente
**Objetivo:** responder en *Detalle de un paciente* por qué el modelo asignó una probabilidad específica, combinando explicabilidad local exacta (`shap.TreeExplainer`) y contexto visual frente a rangos fisiológicos UCI.

### Cambios completados y validados (Opción Combinada A + B)
- [x] `requirements.txt`: fijado `shap==0.54.1` compatible con `scikit-learn==1.6.1`, `numpy==2.4.6` y `numba==0.68.1`.
- [x] `src/explicabilidad.py`: módulo puro (sin Streamlit) con traductor completo de las **158 variables internas** a español y **13 grupos clínicos aditivos**, extracción del `HistGradientBoostingClassifier` interno (`FrozenEstimator` dentro de `CalibratedClassifierCV`), cálculo local exacto con `shap.TreeExplainer` (error de aditividad $< 10^{-10}$, latencia en milisegundos) y comparación normalizada frente a rangos fisiológicos UCI (`comparar_rangos_clinicos()`).
- [x] `app.py` + `src/ui/detalle.py`: conexión del modelo cacheado y `@st.cache_resource` para `TreeExplainer`; nueva sección **«Por qué el modelo estimó este riesgo»** con gráfico Plotly divergente (alternable entre vista agrupada por señal clínica y top variables exactas), listas de principales factores que aumentan/reducen el riesgo y nota técnica de calibración sigmoide; más sección **«Contexto clínico frente a rangos fisiológicos UCI»** con gráfico visual de desviación sobre la tabla estática.
- [x] `tests/test_explicabilidad.py`: 8 pruebas nuevas verificando traducción 158/158, aditividad exacta de SHAP, monotonicidad de la sigmoide, coherencia clínica entre perfiles estables/críticos/incompletos, normalización/recorte de rangos, gráficos Plotly y latencia $< 1\text{ s}$ (**48/48 pruebas aprobadas**).

**Criterio de validación:** tiempos de cálculo verificados, coherencia clínica/matemática y pruebas unitarias en verde (48/48) → **commit de Fase 3**.

---

## Fase 4 — Exportación y reporte clínico (CSV / PDF)
**Objetivo:** completar las opciones de descarga definidas en `preguntas_fase2.md`.

### Decisión a cerrar al iniciar la fase
- Mantener descarga de resultados en **CSV** y definir si se añade informe clínico individual en **PDF** (`fpdf2`).
- En caso afirmativo, incluir: identificación (`icustay`), probabilidad, nivel de riesgo, alerta, variables clave, explicabilidad (Fase 3), origen y aviso académico.

**Criterio de validación:** generación y descarga verificadas en casos completos y con datos faltantes → **commit de Fase 4**.

---

## Fase 5 — Validación integral, documentación final y despliegue
**Objetivo:** dejar el repositorio listo para entrega académica y despliegue en Streamlit Community Cloud.

- Actualizar `README.md` al nuevo flujo de 2 modos y cerrar `preguntas_fase2.md`.
- Verificar instalación limpia desde `requirements.txt` en Python 3.12.
- Ejecutar suite completa de pruebas (`python -m pytest -v`) y recorrido integral de la app.
- Verificar despliegue en Streamlit Community Cloud.

**Criterio de validación:** 100 % de pruebas aprobadas, documentación sincronizada y app validada → **commit de Fase 5**.
