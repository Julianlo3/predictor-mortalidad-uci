# predictor-mortalidad-uci

Aplicación web en Streamlit que estima la probabilidad de que un paciente fallezca durante la hospitalización a partir
de las primeras 48 horas en la Unidad de Cuidados Intensivos (UCI), y lo clasifica en riesgo **bajo, medio o alto**.
Es el despliegue (Fase 6 de CRISP-DM) del proyecto de Inteligencia de Datos de la Universidad del Cauca.

> **Proyecto académico.** No es un dispositivo médico ni debe usarse para tomar decisiones sobre pacientes reales:
> no tiene validación clínica ni pruebas en otros hospitales.

## Qué hace

- **Evaluar pacientes:** se sube un CSV con una fila por paciente y las 158 variables del modelo, o se usan los
  pacientes de ejemplo. La app valida el archivo, calcula la probabilidad, el nivel de riesgo y la alerta, y permite
  descargar los resultados.
- **Detalle de un paciente:** muestra su probabilidad frente a los niveles de riesgo y sus valores en las variables
  más importantes del modelo, al lado de un rango de referencia clínico. Esa tabla no explica la predicción: el
  modelo combina las 158 variables.
- **Sobre el modelo:** desempeño en el grupo de prueba, variables más influyentes y limitaciones.

## Modelo y umbrales

| Elemento | Valor |
|---|---|
| Modelo | `HistGradientBoostingClassifier` calibrado con el método sigmoide (`models/modelo_final_calibrado.joblib`) |
| Datos de entrenamiento | MIMIC-III, 21.139 estancias, 13,2 % de fallecidos |
| Riesgo bajo / medio / alto | probabilidad < 10 % / 10–30 % / ≥ 30 % |
| Alerta | probabilidad ≥ 14,2 % (recall ≥ 70 % en validación) |
| Desempeño en prueba | ROC-AUC 0,835 · AUPRC 0,494 · recall 0,714 · precisión 0,349 |

Los umbrales se fijaron con el grupo de validación en la Fase 4 y se evaluaron en la Fase 5. Están en
`src/modelo.py` y no deben cambiarse sin repetir esa evaluación.

## Formato del archivo de entrada

- CSV con **una fila por paciente** y las **158 columnas** del modelo. `data/plantilla_entrada.csv` tiene los
  nombres exactos; el orden no importa.
- Valores **sin rellenar ni escalar**, como los archivos `X_*_sin_imputar.csv` de la Fase 3. Las celdas vacías se
  permiten: el modelo trabaja con datos faltantes.
- Columna opcional `id_paciente`.
- La app rechaza archivos con columnas faltantes, texto, binarias distintas de 0/1 o valores escalados, y avisa
  cuando hay valores fuera de los rangos fisiológicos usados en el entrenamiento.

## Pacientes de ejemplo

`data/ejemplo_pacientes_sinteticos.csv` tiene 12 pacientes **inventados**: series de 48 horas simuladas con tres
perfiles (estable, intermedio y crítico), transformadas con las mismas reglas de la Fase 3. No contienen datos de
MIMIC-III. Para regenerarlos:

```bash
pip install antropy
python scripts/generar_ejemplos.py
```

`scripts/pipeline_fase3.py` reproduce la construcción de las 158 variables de la Fase 3 V6. La app no lo usa, por eso
`antropy` no está en `requirements.txt`.

## Ejecutar localmente

Requiere Python 3.12 (o 3.13) y las versiones exactas de `requirements.txt`; el modelo se guardó con
scikit-learn 1.6.1 y puede fallar con otra versión.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (en Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
streamlit run app.py
```

Pruebas:

```bash
pip install pytest
python -m pytest -q
```

## Desplegar en Streamlit Community Cloud

1. Entrar a [share.streamlit.io](https://share.streamlit.io) con la cuenta de GitHub que tiene acceso al repositorio.
2. **Create app** → repositorio `Julianlo3/predictor-mortalidad-uci`, rama `main`, archivo principal `app.py`.
3. En **Advanced settings**, elegir **Python 3.12**.
4. **Deploy.** La primera instalación tarda unos minutos.

## Estructura

```
app.py                         Interfaz de Streamlit
src/modelo.py                  Carga del modelo, umbrales y predicción
src/validacion.py              Validación del CSV de entrada
src/referencias.py             Cifras y textos de las Fases 4 y 5
models/                        Modelo final calibrado
data/                          Plantilla y pacientes sintéticos de ejemplo
scripts/                       Generación de los ejemplos (pipeline de la Fase 3)
tests/                         Pruebas
```

## Datos y privacidad

El modelo se entrenó con datos de MIMIC-III, que tienen un acuerdo de uso. Este repositorio no incluye datos de
pacientes: los ejemplos son sintéticos. Antes de hacer público el repositorio o la app, verifiquen con el docente
que publicar el modelo entrenado está permitido.

## Limitaciones

- Datos de un solo hospital, sin validación externa.
- Con el umbral de alerta, 2 de cada 3 alertas son falsas, y el modelo deja en riesgo bajo al 17 % de los fallecidos.
- Depende mucho de la escala de Glasgow: sin ella, su AUPRC baja de 0,596 a 0,329.
- Los cortes de riesgo y el umbral de alerta son propuestas del equipo, no acordadas con personal clínico.
