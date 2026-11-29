# Informe consolidado de Fase 5 — Arquitectura UX, navegación multipágina y auditoría editorial

> Consolidación de las auditorías paralelas realizadas por dos subagentes especializados:
> 1. **Arquitectura UX y navegación** (estructura multipágina, jerarquía visual, botones, flujos y persistencia).
> 2. **Auditoría editorial y de contenido** (textos visibles, eliminación de rasgos «tipo IA», jerga innecesaria, repeticiones, comentarios de código y mapa de cadenas protegidas por pruebas).

---

## 1. Diagnóstico consolidado del estado actual

### 1.1 Problemas de estructura, navegación y UX
1. **Encabezado y banner amarillo fijos en todas las vistas (`app.py:19-24`)**: ocupan ~150 px verticales permanentes incluso mientras se edita la tabla horaria o se revisa SHAP.
2. **Sobrecarga en «Evaluar pacientes» (`src/ui/evaluar.py`)**: concentra entrada manual/CSV, expanders de documentación, lista multipaciente, errores, avisos, métricas, filtros, tabla de resultados y descargas en una sola pestaña (> 2.500 px de scroll).
3. **Transición rota hacia el detalle (`src/ui/evaluar.py:473`, `src/ui/detalle.py:385-400`)**: `st.tabs` no permite saltar con un clic al paciente seleccionado; el estado vacío de *Detalle* es pasivo (sin botón de acción).
4. **Barra lateral estática y subutilizada (`app.py:26-43`)**: ocupa ~300 px solo para mostrar texto fijo que no cambia con la sesión ni ayuda a navegar.
5. **Jerarquía de botones confusa en el formulario manual (`src/ui/evaluar.py:142-313`)**:
   - 7 botones compitiendo en el mismo nivel visual (`use_container_width=True`).
   - *Guardar* y *Calcular riesgo* mezclados 50/50 arriba de la lista de pacientes.
   - *Vaciar lista* (acción destructiva) pegada a *Editar* y *Eliminar* sin confirmación y desalineada en anchos medios.
   - Errores del editor mostrados al final de la página en lugar de junto al formulario.
6. **Apilamiento de banners y detalles visuales pendientes**:
   - Doble aviso simultáneo al pulsar *Editar* (`st.success` + `st.info` en `evaluar.py:62, 140`).
   - Múltiples `st.info` apilados cuando `src/series.py` genera varios avisos de limpieza/edad/registros.
   - En `sobre_modelo.py:37-45`, el gráfico de importancia global muestra nombres técnicos en inglés (`gcs_ultimo`, `spo2_higuchi_fd`) y omite `displayModeBar: False`.

### 1.2 Problemas editoriales, tono «tipo IA» y repeticiones
1. **15 emojis decorativos en la interfaz** (`🏥`, `⚠️`, `✏️`, `🧪`, `➕`, `💾`, `📊`, `🗑️`, `🧹`, `📖`, `📄` en `app.py` y `src/ui/evaluar.py`), que dan apariencia de plantilla generada automáticamente.
2. **Jerga interna de desarrollo expuesta al usuario final**:
   - Referencias a fases del proyecto (`en la Fase 4 del proyecto`, `en el grupo de prueba del proyecto`).
   - Nombres de librerías, clases o métricas crudas sin traducción (`antropy`, `TreeExplainer`, `log-odds`, `185 árboles`, `dataset original`, `nulos`, `Top variables`, `Fuera de dominio (< 15)`, `Recall`, `Brier score`, nombres crudos en inglés en importancia global).
3. **Repeticiones innecesarias**:
   - «158 variables internas calculadas automáticamente» repetido 6 veces.
   - «Se aceptan celdas vacías (nulos)» repetido 15 veces entre intro, expander, tooltips y `src/formulario.py`.
   - Misma frase repetida 4 veces para `height`, `day` y `mortality` en `src/ui/evaluar.py`.
4. **Inconsistencias menores**:
   - Tooltip del botón de ejemplo promete siempre *SINT-03* aunque rota entre 6 pacientes.
   - Ortografía/unidades mixtas: `Frecuencia cardiaca` vs `Frecuencia cardíaca`, `rpm` vs `resp/min`, `latidos/min` vs `lpm`.
5. **Comentarios de código artificiales o internos**: menciones a `Fase 2/3/4/5`, `Parte A / Parte B`, banners `# ----` y comentarios obvios que parafrasean la línea siguiente.

---

## 2. Arquitectura multipágina definida (`st.navigation`)

Se reemplazan las pestañas monolíticas por **5 páginas enfocadas** organizadas en **2 grupos** en la barra lateral, sin páginas de relleno:

| Grupo | Página | Módulo | Propósito principal |
|---|---|---|---|
| **Evaluación** | **Inicio** *(por defecto)* | `src/ui/inicio.py` | Presentación sobria del proyecto (Universidad del Cauca, MIMIC-III), flujo en 3 pasos, criterios de riesgo, alcance no clínico y accesos directos (*Ir al predictor*, *Probar 12 casos de ejemplo*, *Consultar variables*). |
| **Evaluación** | **Predictor** | `src/ui/evaluar.py` | Ingreso manual multipaciente (con persistencia de borrador al cambiar de página) o carga CSV, validación junto al editor, bandeja de pacientes con `st.popover` para *Vaciar lista*, métricas del lote, filtros, tabla de resultados, salto directo a *Detalle y explicabilidad* y descargas CSV. |
| **Evaluación** | **Detalle y explicabilidad** | `src/ui/detalle.py` | Estado vacío con CTAs (*Ir al predictor* / *Cargar 12 casos de ejemplo*), botón *Volver al predictor*, selector sincronizado con `detalle_paciente_id`, probabilidad frente a umbrales, cobertura y calidad de datos, explicabilidad local SHAP (agrupada / individual) con nota técnica plegable, comparación con rangos fisiológicos UCI y descarga CSV individual. |
| **Referencia** | **Variables y formatos** | `src/ui/variables.py` | Fuente única de documentación dentro de la app: descargas de plantilla CSV (18 columnas) y casos de ejemplo, tabla filtrable de columnas construida desde `src/series.py`/`src/formulario.py`/`src/caracteristicas.py`, reglas de limpieza y desglose de las 158 variables derivadas. |
| **Referencia** | **Sobre el modelo** | `src/ui/sobre_modelo.py` | 4 KPIs principales en tarjetas, desempeño completo y estratificación por riesgo en la cohorte de prueba (3.171 estancias), gráfico de importancia global traducido a español con `describir_variable()` y limitaciones transparentes. |

### Barra lateral operativa y ligera
Debajo del menú de `st.navigation`:
- **Estado de evaluación activa**: conteo de pacientes y alertas en sesión + botón `tertiary` *Limpiar resultados* (o indicación discreta «Sin evaluación activa»).
- **Cortes de riesgo y alerta** dentro de un `st.expander` cerrado por defecto (sin muro de texto permanente).
- **Pie institucional discreto**: Universidad del Cauca · Uso académico, no clínico.

### Persistencia de estado entre páginas (`st.session_state`)
En `st.navigation`, las claves ligadas a widgets se limpian al salir de la página. Por ello el estado persistente se guarda en claves independientes de widgets:
- Resultados: `pred`, `X`, `meta`, `origen`, `errores`, `avisos`.
- Navegación/filtros: `pred_modo`, `detalle_paciente_id`, `res_filtros`.
- Borrador del formulario manual: `f_borrador` (`id_paciente`, `age`, `gender`, `weight`, `tabla`), `f_pacientes`, `f_editando`, `f_tabla_version`.

---

## 3. Plan visual y de diseño

- **Tema nativo en `.streamlit/config.toml`**: paleta sobria hospitalaria/académica (`#0F6CBD`, fondo `#FFFFFF`, secundario `#F5F7FA`, texto `#182433`, colores semánticos `#2E8B57`, `#E08A1E`, `#C0392B`, bordes `#DCE3EC`, sidebar diferenciada `#F8FAFC`).
- **CSS mínimo y mantenible (`src/ui/estilos.py`)**: `max-width: 1180px` en `.block-container`, clases sobrias `.uci-kicker`, `.uci-bajada`, `.uci-aviso` (borde azul izquierdo en lugar del banner amarillo invasivo) y `.uci-sidebar-meta`.
- **Componentes nativos de Streamlit 1.67**: `st.container(border=True)` para tarjetas, `st.badge` para nivel de riesgo/alerta/edición, `st.segmented_control` para selector de modo y agrupación SHAP, `st.popover` para confirmar *Vaciar lista*, y `config={"displayModeBar": False}` en todos los gráficos Plotly.
- **Regla de botones**: máximo **1 botón `primary`** por bloque de tarea; acciones secundarias y descargas en `secondary`; utilidades, cancelaciones, saltos de referencia y borrados en `tertiary`.
- **Cero emojis decorativos** en títulos, botones, expanders ni alertas; íconos `:material/...:` reservados a la navegación lateral.

---

## 4. Plan editorial y limpieza de textos

### Criterios de redacción aplicados
- **Trato formal consistente (`usted`)**, español académico-clínico sobrio, natural y directo, sin muletillas de IA ni signos de exclamación.
- **Formato homogéneo**: coma decimal (`14,2 %`, `0,835`), guion medio (`–`) en rangos, `Frecuencia cardíaca` con tilde, unidades consistentes (`lpm`, `resp/min`).
- **Eliminación de jerga innecesaria en UI**:
  - `antropy` → «complejidad temporal» (`GRUPO_COMPLEJIDAD = "Complejidad temporal"`, columna CSV `Sin_complejidad_temporal`).
  - `log-odds` y `TreeExplainer` → «contribución SHAP» en ejes/hovers y explicación clara dentro de un `st.expander` opcional de nota técnica.
  - `nulos` → «celdas vacías» / «sin dato».
  - `dataset original` → «formato de MIMIC-III» / «columnas esperadas».
  - `Fuera de dominio (< 15)` → `Menor de 15 años` (actualizando las 2 aserciones exactas en `tests/test_detalle.py`).
  - Importancia global en `sobre_modelo.py`: traducir las 15 variables con `describir_variable()` en español.
  - `Recall` → `Sensibilidad (Recall)`, `Brier score` → `Puntaje de Brier`, aclarando `AUPRC` en su descripción.
- **Limpieza de comentarios internos**: retirar menciones a `Fase 2/3/4/5`, `Parte A / Parte B`, banners `# ----` y comentarios obvios en `src/` y `tests/`.

---

## 5. Contratos protegidos por pruebas (`tests/`)

Se preservan íntegramente todos los contratos funcionales verificados por las 52 pruebas actuales:
- Firmas e importaciones de `src/ui/detalle.py`: `COLOR_AUMENTA`, `COLOR_REDUCE`, `crear_grafico_riesgo`, `crear_grafico_shap`, `crear_grafico_rangos_clinicos` (y anotaciones `"Bajo"`, `"Medio"`, `"Alto"`, `"Alerta"`).
- Firmas e importaciones de `src/ui/evaluar.py`: `_estilo_tabla_resultados` (además de `render_predictor` / alias `render_tab_evaluar` si hiciera falta).
- 13 grupos exactos en `src/explicabilidad.py` (incluyendo `"Escala de Glasgow"` y `"Complejidad temporal"`).
- Códigos `AvisoClinico.codigo` y columnas exactas de tablas/CSVs en `src/detalle.py` y `src/exportacion.py`.
- Substrings de validación en `src/series.py`, `src/formulario.py` y `src/modelo.py`.
- Única actualización intencional en tests existentes: `tests/test_detalle.py` (`"Fuera de dominio (< 15)"` → `"Menor de 15 años"`).

---

## 6. Mapa de archivos a crear y actualizar

| Archivo | Cambio |
|---|---|
| `.streamlit/config.toml` | Tokens nativos de tema verificado en Streamlit 1.67 |
| `src/ui/estilos.py` | **Nuevo**: CSS mínimo + helpers visuales (`aplicar_estilos`, `encabezado_pagina`, `badge_riesgo`, `badge_alerta`, `franja_aviso`) |
| `src/ui/comunes.py` | Modelo cacheado, estado de sesión persistente, helpers de navegación (`ir_a`, `abrir_detalle_paciente`, `cargar_lote_ejemplo`) |
| `src/ui/inicio.py` | **Nuevo**: página de Inicio sobria con flujo, umbrales, alcance no clínico y CTAs |
| `src/ui/variables.py` | **Nuevo**: página de Variables y formatos con descargas, tabla filtrable de 18 columnas, reglas de limpieza y desglose de 158 variables |
| `src/ui/evaluar.py` | Refactor a `render_predictor()` con persistencia de borrador, jerarquía limpia de botones, `st.popover`, avisos agrupados y salto directo a Detalle |
| `src/ui/detalle.py` | Refactor a `render_detalle()` con estado vacío con CTAs, sincronización de paciente, tarjetas, badges, SHAP con nota plegable y copia sobria |
| `src/ui/sobre_modelo.py` | Refactor con 4 KPIs, tablas lado a lado, importancia global traducida a español y `displayModeBar: False` |
| `app.py` | Orquestador multipágina con `st.navigation` (2 grupos, 5 páginas) y sidebar dinámico compacto |
| `src/referencias.py`, `src/detalle.py`, `src/formulario.py`, `src/explicabilidad.py`, `src/series.py`, `src/exportacion.py`, `src/modelo.py`, `src/caracteristicas.py` | Limpieza editorial, unificación de unidades/tildes, adición de `GRUPOS_158_VARIABLES` y depuración de comentarios internos |
| `tests/test_detalle.py`, `tests/test_ui_fase5.py` | Actualización de `"Menor de 15 años"` + nuevas pruebas de diccionario de variables, grupos de 158 variables y ausencia de emojis decorativos en UI |
