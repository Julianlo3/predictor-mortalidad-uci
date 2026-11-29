"""Pruebas de estructura multipágina, gráficos visuales SVG/Plotly y limpieza editorial de la UI."""
from pathlib import Path

from src.explicabilidad import describir_variable
from src.referencias import GRUPOS_158_VARIABLES, IMPORTANCIA
from src.series import ORDEN_PLANTILLA
from src.ui.graficos_svg import (
    svg_escala_umbrales,
    svg_flujo_pipeline,
    svg_ilustracion_uci,
    svg_marca_sidebar,
)
from src.ui.sobre_modelo import crear_grafico_concentracion_riesgo
from src.ui.variables import construir_tabla_variables_csv, crear_grafico_grupos_158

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


def test_svgs_y_graficos_visuales_validos_sin_emojis():
    for fn in (svg_marca_sidebar, svg_ilustracion_uci, svg_escala_umbrales, svg_flujo_pipeline):
        markup = fn()
        assert "<svg" in markup and "</svg>" in markup
        for emoji in EMOJIS_DECORATIVOS:
            assert emoji not in markup

    fig_grupos = crear_grafico_grupos_158()
    assert sum(fig_grupos.data[0].x) == 158

    fig_conc = crear_grafico_concentracion_riesgo()
    assert len(fig_conc.data) == 2
    assert sum(fig_conc.data[0].y) == 100 and sum(fig_conc.data[1].y) == 100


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
    import src.ui.graficos_svg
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
    assert callable(src.ui.graficos_svg.svg_ilustracion_uci)
