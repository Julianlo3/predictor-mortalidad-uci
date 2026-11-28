# Plan de implementación por fases — `predictor-mortalidad-uci`

> Hoja de ruta paso a paso para refactorizar, completar y validar la aplicación en Streamlit bajo el enfoque unificado de **variables clínicas originales por hora**.
> **Regla de trabajo:** no se avanza a la siguiente fase sin validar la actual. Al completar y validar cada fase se realiza un **commit** limpio en Git.

---

## Estado general

| Fase | Nombre | Estado | Commit |
|---|---|---|---|
| **Fase 0** | Documentación base, contexto del dataset y auditoría arquitectónica | ✅ Completada | Commit Fase 0 |
| **Fase 1** | Refactor unificado de entrada (Formulario horario + CSV original) | 🔄 Siguiente | — |
| **Fase 2** | Resultados, detalle del paciente y umbrales | ⏳ Pendiente | — |
| **Fase 3** | Explicabilidad por paciente | ⏳ Pendiente | — |
| **Fase 4** | Exportación y reporte clínico (CSV / PDF) | ⏳ Pendiente | — |
| **Fase 5** | Validación integral, documentación final y despliegue | ⏳ Pendiente | — |

---

## Decisiones arquitectónicas cerradas (Fase 0 / Fase 1)

1. **Dos únicos modos de entrada**, ambos centrados exclusivamente en las **variables clínicas originales** (el sistema calcula las 158 variables del modelo automáticamente tras la carga):
   - **Formulario manual (1 paciente):** datos demográficos arriba (`id_paciente`, `age`, `gender`, `weight`) + **tabla editable por hora** (`st.data_editor`) con las variables clínicas normales (`hours` y mediciones vitales/laboratorios/Glasgow).
   - **Cargar CSV:** archivo `.csv` con una fila por momento de registro en el formato del dataset original (1 o varios pacientes).
2. **Se elimina el modo de carga de CSV de 158 variables ya calculadas** (junto con su plantilla `data/plantilla_entrada.csv` y archivo auxiliar de UI), para evitar confusión a usuarios externos.
3. **Formato de archivo admitido:** únicamente **`.csv`** (no se añade soporte `.xlsx`).
4. **Edad mayor a 90 años (`age > 90`):** se **trunca automáticamente a `90`** (igual que en el entrenamiento con MIMIC-III) y se muestra un **aviso informativo** al usuario.
5. **Columnas del dataset original no usadas por el modelo (`day`, `height`, `mortality` y columnas extra):** se **aceptan sin error**, se descartan antes del modelado y se muestra un **aviso explícito** indicando que no se tendrán en cuenta para la predicción.

---

## Fase 0 — Documentación base, contexto del dataset y auditoría
**Objetivo:** documentar las 18 variables del dataset de entrenamiento, cerrar las decisiones de entrada y auditar todas las falencias heredadas antes de modificar el código.

- [x] Crear `docs/contexto_variables.md` con las 18 variables originales, reglas de limpieza y mapeo a las 158 features.
- [x] Documentar en `docs/plan_fases.md` el enfoque unificado (Formulario horario + CSV original) y la auditoría de falencias a corregir.
- [x] Validar Fase 0 y hacer el commit correspondiente.

### Auditoría de falencias anteriores a resolver con el nuevo enfoque

| # | Archivo afectado | Falencia detectada en la versión actual | Cómo se corrige en el nuevo enfoque |
|---|---|---|---|
| 1 | `app.py`, `src/formulario.py`, `data/` | Existían 3 modos incompatibles (formulario con ~70 campos estadísticos manuales, CSV de series y CSV de 158 variables), obligando al usuario a ver o calcular `mean`, `min`, `max`, `std`, etc. | Se unifica toda la app en **2 modos** (Formulario con tabla editable por hora + CSV original). Ambos entran al mismo pipeline `procesar_series → construir_variables`. Se elimina `data/plantilla_entrada.csv` y el modo de 158 variables. |
| 2 | `src/caracteristicas.py` | `_complejidad_segura` envuelve `import antropy` en `except Exception:`, tragándose silenciosamente `ModuleNotFoundError` y devolviendo 70 `NaN` sin avisar si falta la librería. | Importar `antropy` fuera del `try/except` (o no capturar `ImportError`) para fallar explícitamente si el entorno está incompleto, e instalar `requirements.txt` completo en `.venv`. |
| 3 | `src/formulario.py` | Aproximaba `shock_index` a partir de agregados, tenía bugs en `falta_*` (ej. `falta_gcs = 1` si solo se llenaba `gcs_ultimo`) y omitía validaciones (`ult12`, `systolic_bp >= diastolic_bp`, enteros en Glasgow). | Desaparecen por diseño: el formulario ahora recoge registros clínicos por hora y calcula `shock_index`, agregados, ventanas y `falta_*` con el código exacto de la Fase 3. |
| 4 | `src/series.py`, `src/caracteristicas.py` | `caracteristicas.py` descartaba silenciosamente `day`, `height`, `mortality`, valores fuera de rango fisiológico y `systolic BP < diastolic BP`, sin informar al usuario. | `series.py` detecta y reporta con avisos claros: (a) columnas ignoradas (`day`, `height`, `mortality` u otras extra), (b) edades `> 90` truncadas a `90`, y (c) mediciones descartadas por rango fisiológico o `systolic BP < diastolic BP`. |
| 5 | `src/series.py` | No truncaba `age > 90` a `90`, no validaba `age <= 0` ni valores infinitos (`np.isinf`), no reconocía la columna `id` (solo `id_paciente`/`icustay`) y daba un error poco claro si alguien subía un CSV de 158 variables. | Añadir truncamiento de `age > 90` con aviso, rechazo de `age <= 0` e infinitos, unificación de IDs (`icustay`, `id_paciente`, `id`) y mensaje orientador si se detectan columnas pre-agregadas. |
| 6 | `src/validacion.py` | Tenía reglas pensadas para CSVs de 158 variables (detección de datos escalados con `RuntimeWarning` si `systolic_bp_mean` era todo `NaN`, permisos de IDs duplicados). | Simplificar `validacion.py` a un contrato interno limpio sobre la salida del pipeline (158 columnas, sin infinitos, binarias válidas, sin `RuntimeWarning`, índice único). |
| 7 | `app.py` | En *Detalle de un paciente*, mostraba avisos de aproximación del formulario (`shock_index` aproximado) y fallaba si había `id_paciente` duplicados (`pred.loc[paciente]` devolvía `DataFrame`); además los errores/avisos podían quedar pegados al cambiar de modo. | Eliminar lógica obsoleta de `aproximado` por `shock_index`, blindar la selección del paciente en el detalle por índice único/posicional, y limpiar/aislar el estado al cambiar de modo. |
| 8 | `.venv`, `tests/` | `.venv` no tenía `antropy`, `numba`, `llvmlite` ni `pytest`; `tests/test_app.py` dependía de `plantilla_entrada.csv` y `ejemplo_pacientes_sinteticos.csv`. | Sincronizar `.venv` con `requirements.txt` + `pytest`, y refactorizar las pruebas en torno al flujo unificado (CSV original + formulario horario). |

**Criterio de validación:** documentos y auditoría aprobados → **commit de Fase 0**.

---

## Fase 1 — Refactor unificado de entrada (Formulario horario + CSV original)
**Objetivo:** reconstruir toda la capa de entrada y carga de datos alrededor del flujo único de variables originales por hora.

- Sincronizar entorno local `.venv` (`requirements.txt` + `pytest`).
- Corregir `src/caracteristicas.py` (sin `ImportError` silencioso; fidelidad exacta con Fase 3 V6).
- Robustecer `src/series.py`:
  - Aceptar `icustay`, `id_paciente`, `id` (o sin ID para 1 paciente).
  - Avisar explícitamente cuando se ignoran `day`, `height`, `mortality` u otras columnas extra.
  - Truncar `age > 90` → `90` con aviso informativo; rechazar `age <= 0` y valores infinitos; advertir `age < 15`.
  - Avisar cuando se descartan mediciones por rango fisiológico o `systolic BP < diastolic BP`.
  - Detectar si el usuario subió por error un CSV ya agregado y dar un mensaje claro.
- Reescribir `src/formulario.py` con esquema de tabla editable por hora (`st.data_editor`), filas iniciales sugeridas, validación de entrada y conversión directa al formato de `procesar_series()`.
- Simplificar `src/validacion.py` como verificación interna post-pipeline (sin `RuntimeWarning`).
- Actualizar `app.py` a los **2 modos** (Formulario horario y Cargar CSV), actualizar carga del paciente de ejemplo en el formulario desde `data/ejemplo_series_sinteticas.csv` y limpiar referencias al modo de 158 variables.
- Limpiar `data/` y `scripts/generar_ejemplos.py` (eliminar `data/plantilla_entrada.csv` y `data/ejemplo_pacientes_sinteticos.csv`; mejorar orden de columnas en `data/plantilla_series_horarias.csv`).
- Actualizar y ampliar `tests/test_app.py` y `tests/test_entradas.py` cubriendo todos los casos borde.

**Criterio de validación:** `python -m pytest -v` 100 % en verde + prueba manual de ambos modos en Streamlit → **commit de Fase 1**.

---

## Fase 2 — Resultados, detalle del paciente y umbrales
**Objetivo:** garantizar que la vista de resultados y el detalle individual sean sólidos y coherentes con el nuevo flujo.

- Blindar la pestaña *Detalle de un paciente* en `app.py` (manejo seguro de selección y valores faltantes).
- Verificar la presentación de probabilidad calibrada, cortes de riesgo (`< 10 %`, `10–30 %`, `≥ 30 %`) y umbral de alerta (`≥ 14,2 %`).
- Revisar textos y advertencias clínicas (ausencia de Glasgow, pacientes con `< 20` registros donde `antropy` queda como faltante, pacientes con edad truncada a 90).

**Criterio de validación:** pruebas automatizadas y revisión visual en pantallas amplias y angostas → **commit de Fase 2**.

---

## Fase 3 — Explicabilidad por paciente
**Objetivo:** definir e implementar la estrategia definitiva de explicabilidad individual.

### Decisión a cerrar al iniciar la fase
- **Opción A (`shap.TreeExplainer`):** explicabilidad individual sobre el `HistGradientBoostingClassifier` interno (con nota técnica sobre calibración sigmoide; `numba`/`llvmlite` ya forman parte del stack).
- **Opción B (clínica nativa con `plotly`):** mejorar la comparación visual de variables clave del paciente frente a rangos fisiológicos UCI.
- **Combinada (A + B):** factores locales que aumentan/reducen el riesgo del paciente + tabla de referencia clínica.

**Criterio de validación:** tiempos de cálculo verificados, coherencia clínica/matemática y pruebas unitarias → **commit de Fase 3**.

---

## Fase 4 — Exportación y reporte clínico (CSV / PDF)
**Objetivo:** completar las opciones de descarga definidas en `preguntas_fase2.md`.

### Decisión a cerrar al iniciar la fase
- Mantener descarga de resultados en **CSV** y definir si se añade informe clínico individual en **PDF** (`fpdf2`).
- En caso afirmativo, incluir: identificación del paciente, probabilidad, nivel de riesgo, alerta, variables clave, explicabilidad (Fase 3), origen y aviso académico.

**Criterio de validación:** generación y descarga verificadas en casos completos y con datos faltantes → **commit de Fase 4**.

---

## Fase 5 — Validación integral, documentación final y despliegue
**Objetivo:** dejar el repositorio listo para entrega académica y despliegue en Streamlit Community Cloud.

- Actualizar `README.md` al nuevo flujo de 2 modos y cerrar `preguntas_fase2.md`.
- Verificar instalación limpia desde `requirements.txt` en Python 3.12.
- Ejecutar suite completa de pruebas (`python -m pytest -v`) y recorrido integral de la app.
- Verificar despliegue en Streamlit Community Cloud.

**Criterio de validación:** 100 % de pruebas aprobadas, documentación sincronizada y app validada → **commit de Fase 5**.
