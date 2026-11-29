"""Pruebas de estructura multipágina, diccionario de variables y limpieza editorial de la UI."""
from pathlib import Path

from src.explicabilidad import describir_variable
from src.referencias import GRUPOS_158_VARIABLES, IMPORTANCIA
from src.series import ORDEN_PLANTILLA
from src.ui.variables import construir_tabla_variables_csv

RAIZ = Path(__file__).resolve().parents[1]
EMOJIS_DECORATIVOS = ("🏥", "⚠️", "✏️", "🧪", "➕", "💾", "📊", "🗑️", "🧹", "📖", "📄")


def test_tabla_variables_csv_cubre_las_18_columnas_originales():
    df = construir_tabla_variables_csv()
    assert len(df) == 18
    assert list(df["Columna CSV"]) == ORDEN_PLANTILLA
    assert set(df["Categoría"]) == {"Obligatoria", "Medición clínica", "Opcional", "Omitida al predecir"}
    assert df.loc[df["Obligatoria"] == "Sí", "Columna CSV"].tolist() == ["hours", "age", "gender"]


def test_grupos_158_variables_suman_exactamente_158_y_traduce_importancia():
    assert sum(cant for _, cant, _ in GRUPOS_158_VARIABLES) == 158
    for var, _ in IMPORTANCIA:
        info = describir_variable(var)
        assert info.etiqueta and info.etiqueta != var


def test_interfaz_sin_emojis_decorativos_y_modulos_importables():
    archivos_ui = [RAIZ / "app.py"] + sorted((RAIZ / "src" / "ui").glob("*.py"))
    for ruta in archivos_ui:
        contenido = ruta.read_text(encoding="utf-8")
        for emoji in EMOJIS_DECORATIVOS:
            assert emoji not in contenido, f"Emoji decorativo {emoji!r} encontrado en {ruta.name}"

    import src.ui.comunes
    import src.ui.detalle
    import src.ui.estilos
    import src.ui.evaluar
    import src.ui.inicio
    import src.ui.sobre_modelo
    import src.ui.variables

    assert callable(src.ui.inicio.render_inicio)
    assert callable(src.ui.evaluar.render_predictor)
    assert callable(src.ui.detalle.render_detalle)
    assert callable(src.ui.variables.render_variables)
    assert callable(src.ui.sobre_modelo.render_sobre_modelo)
    assert callable(src.ui.estilos.aplicar_estilos)
    assert callable(src.ui.comunes.asegurar_estado_sesion)
