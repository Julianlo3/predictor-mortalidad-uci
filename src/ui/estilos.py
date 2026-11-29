"""Estilos CSS limpios y componentes visuales con acentos cromáticos para la aplicación."""
from html import escape

import streamlit as st

_CSS_GLOBAL = """
<style>
section[data-testid="stMain"] .block-container {
    max-width: 1180px;
}
.uci-header {
    border-left: 4px solid #0F6CBD;
    padding-left: 0.9rem;
    margin: 0.15rem 0 1.25rem 0;
}
.uci-kicker-pill {
    display: inline-block;
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.05em;
    text-transform: uppercase;
    color: #0B5CAD;
    background-color: #EEF5FC;
    border: 1px solid #C7DEF4;
    border-radius: 999px;
    padding: 0.18rem 0.65rem;
    margin-bottom: 0.45rem;
}
.uci-titulo {
    font-size: 1.9rem;
    font-weight: 700;
    color: #182433;
    line-height: 1.2;
    margin: 0 0 0.35rem 0;
}
.uci-bajada {
    font-size: 0.96rem;
    color: #475569;
    max-width: 74ch;
    line-height: 1.5;
    margin: 0;
}
.uci-hero {
    background: linear-gradient(135deg, #0A3666 0%, #0F6CBD 66%, #1B80D6 100%);
    border-radius: 0.85rem;
    padding: 1.65rem 1.85rem;
    color: #FFFFFF;
    margin: 0.15rem 0 1.25rem 0;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 1.4rem;
    box-shadow: 0 6px 20px rgba(10, 54, 102, 0.14);
}
.uci-hero-text {
    flex: 1 1 360px;
    min-width: 260px;
}
.uci-hero-kicker {
    display: inline-block;
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.07em;
    text-transform: uppercase;
    color: #E0F2FE;
    background: rgba(255, 255, 255, 0.14);
    border: 1px solid rgba(255, 255, 255, 0.24);
    border-radius: 999px;
    padding: 0.2rem 0.7rem;
    margin-bottom: 0.65rem;
}
.uci-hero-title {
    font-size: 2.05rem;
    font-weight: 700;
    line-height: 1.18;
    margin: 0 0 0.55rem 0;
    color: #FFFFFF;
}
.uci-hero-sub {
    font-size: 0.98rem;
    line-height: 1.5;
    color: rgba(255, 255, 255, 0.9);
    margin: 0 0 0.95rem 0;
    max-width: 60ch;
}
.uci-hero-chips {
    display: flex;
    flex-wrap: wrap;
    gap: 0.45rem;
}
.uci-hero-chip {
    font-size: 0.78rem;
    font-weight: 600;
    color: #F0F9FF;
    background: rgba(255, 255, 255, 0.15);
    border: 1px solid rgba(255, 255, 255, 0.22);
    border-radius: 0.45rem;
    padding: 0.24rem 0.6rem;
}
.uci-hero-art {
    flex: 0 1 286px;
    display: flex;
    justify-content: center;
}
.uci-kpi {
    background: #FFFFFF;
    border: 1px solid #DCE3EC;
    border-top: 3px solid var(--acento, #0F6CBD);
    border-radius: 0.6rem;
    padding: 0.85rem 1rem;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
    height: 100%;
}
.uci-kpi-label {
    font-size: 0.8rem;
    font-weight: 600;
    color: #526071;
    margin-bottom: 0.25rem;
}
.uci-kpi-val {
    font-size: 1.65rem;
    font-weight: 700;
    color: var(--valor-color, #182433);
    line-height: 1.2;
}
.uci-kpi-sub {
    font-size: 0.78rem;
    color: #64748B;
    margin-top: 0.25rem;
}
.uci-paso {
    background: #FFFFFF;
    border: 1px solid #DCE3EC;
    border-top: 3px solid #0F6CBD;
    border-radius: 0.65rem;
    padding: 1rem 1.05rem;
    height: 100%;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
}
.uci-paso-num {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 28px;
    height: 28px;
    border-radius: 999px;
    background: #EEF5FC;
    color: #0B5CAD;
    font-size: 0.8rem;
    font-weight: 700;
    margin-bottom: 0.55rem;
}
.uci-paso-title {
    font-size: 0.96rem;
    font-weight: 700;
    color: #182433;
    margin-bottom: 0.3rem;
}
.uci-paso-desc {
    font-size: 0.86rem;
    color: #475569;
    line-height: 1.48;
}
.uci-riesgo-item {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 0.75rem;
    padding: 0.55rem 0.8rem;
    margin-bottom: 0.45rem;
    border-radius: 0.45rem;
    border: 1px solid #E2E8F0;
    border-left: 4px solid var(--acento, #0F6CBD);
    background: var(--fondo, #F8FAFC);
    font-size: 0.86rem;
}
.uci-riesgo-item strong {
    color: #182433;
}
.uci-riesgo-meta {
    color: #475569;
    font-size: 0.82rem;
    text-align: right;
}
.uci-prop-bar {
    display: flex;
    height: 10px;
    width: 100%;
    border-radius: 999px;
    overflow: hidden;
    background: #E2E8F0;
    margin: 0.4rem 0 0.75rem 0;
}
.uci-factor-card {
    background: #FFFFFF;
    border: 1px solid #DCE3EC;
    border-top: 3px solid var(--acento, #0F6CBD);
    border-radius: 0.6rem;
    overflow: hidden;
    height: 100%;
}
.uci-factor-head {
    background: var(--fondo, #EEF5FC);
    color: var(--titulo-color, #182433);
    font-size: 0.88rem;
    font-weight: 700;
    padding: 0.55rem 0.9rem;
    border-bottom: 1px solid #E2E8F0;
}
.uci-factor-body {
    padding: 0.75rem 0.95rem;
    font-size: 0.87rem;
    color: #182433;
    line-height: 1.5;
}
.uci-factor-body ul {
    margin: 0;
    padding-left: 1.1rem;
}
.uci-factor-body li {
    margin-bottom: 0.32rem;
}
.uci-limit-card {
    background: #FFFFFF;
    border: 1px solid #DCE3EC;
    border-top: 3px solid #E08A1E;
    border-radius: 0.6rem;
    padding: 0.85rem 0.95rem;
    height: 100%;
    margin-bottom: 0.75rem;
}
.uci-limit-title {
    font-size: 0.88rem;
    font-weight: 700;
    color: #9A5507;
    margin-bottom: 0.25rem;
}
.uci-limit-text {
    font-size: 0.85rem;
    color: #475569;
    line-height: 1.45;
}
.uci-aviso {
    border-left: 4px solid #0F6CBD;
    background-color: #EEF5FC;
    border-top: 1px solid #D3E4F7;
    border-right: 1px solid #D3E4F7;
    border-bottom: 1px solid #D3E4F7;
    padding: 0.85rem 1rem;
    border-radius: 0.5rem;
    color: #1E3A5F;
    font-size: 0.89rem;
    line-height: 1.5;
    margin: 0.9rem 0 0.5rem 0;
}
.uci-sidebar-brand {
    display: flex;
    align-items: center;
    gap: 0.65rem;
    padding: 0.2rem 0 0.5rem 0;
}
.uci-brand-title {
    font-size: 1rem;
    font-weight: 700;
    color: #182433;
    line-height: 1.15;
}
.uci-brand-sub {
    font-size: 0.76rem;
    color: #526071;
}
.uci-sidebar-card {
    border: 1px solid #DCE3EC;
    border-left: 3.5px solid var(--acento, #0F6CBD);
    background: #FFFFFF;
    border-radius: 0.5rem;
    padding: 0.6rem 0.75rem;
    font-size: 0.82rem;
    color: #334155;
    line-height: 1.45;
    margin-bottom: 0.45rem;
}
.uci-dot {
    display: inline-block;
    width: 8px;
    height: 8px;
    border-radius: 999px;
    margin-right: 6px;
}
.uci-sidebar-meta {
    font-size: 0.78rem;
    color: #526071;
    line-height: 1.45;
    margin-top: 0.6rem;
}
</style>
"""

_COLOR_BADGE_RIESGO = {"Bajo": "green", "Medio": "orange", "Alto": "red"}


def aplicar_estilos() -> None:
    st.markdown(_CSS_GLOBAL, unsafe_allow_html=True)


def encabezado_pagina(kicker: str, titulo: str, bajada: str = "") -> None:
    partes = [
        "<div class='uci-header'>",
        f"<div class='uci-kicker-pill'>{escape(kicker)}</div>",
        f"<h1 class='uci-titulo'>{escape(titulo)}</h1>",
    ]
    if bajada:
        partes.append(f"<p class='uci-bajada'>{escape(bajada)}</p>")
    partes.append("</div>")
    st.html("\n".join(partes))


def hero_inicio(kicker: str, titulo: str, subtitulo: str, chips: tuple[str, ...], svg_art: str) -> None:
    chips_html = "".join(f"<span class='uci-hero-chip'>{escape(c)}</span>" for c in chips)
    html = f"""
    <div class="uci-hero">
      <div class="uci-hero-text">
        <div class="uci-hero-kicker">{escape(kicker)}</div>
        <h1 class="uci-hero-title">{escape(titulo)}</h1>
        <p class="uci-hero-sub">{escape(subtitulo)}</p>
        <div class="uci-hero-chips">{chips_html}</div>
      </div>
      <div class="uci-hero-art">{svg_art}</div>
    </div>
    """
    st.html(html)


def tarjeta_kpi(
    etiqueta: str,
    valor: str | int,
    detalle: str = "",
    acento: str = "#0F6CBD",
    colorear_valor: bool = False,
) -> None:
    valor_color = acento if colorear_valor else "#182433"
    sub = f"<div class='uci-kpi-sub'>{escape(detalle)}</div>" if detalle else ""
    st.html(
        f"<div class='uci-kpi' style='--acento:{acento};--valor-color:{valor_color};'>"
        f"<div class='uci-kpi-label'>{escape(etiqueta)}</div>"
        f"<div class='uci-kpi-val'>{escape(str(valor))}</div>"
        f"{sub}</div>"
    )


def tarjeta_paso(numero: str, titulo: str, descripcion: str) -> None:
    st.html(
        f"<div class='uci-paso'>"
        f"<div class='uci-paso-num'>{escape(numero)}</div>"
        f"<div class='uci-paso-title'>{escape(titulo)}</div>"
        f"<div class='uci-paso-desc'>{escape(descripcion)}</div>"
        f"</div>"
    )


def tarjeta_nivel_riesgo(titulo: str, rango: str, alerta_txt: str, mortalidad: str, acento: str, fondo: str) -> None:
    st.html(
        f"<div class='uci-riesgo-item' style='--acento:{acento};--fondo:{fondo};'>"
        f"<div><strong>{escape(titulo)}</strong> · {escape(rango)}</div>"
        f"<div class='uci-riesgo-meta'>{escape(alerta_txt)} · Mortalidad prueba: <strong>{escape(mortalidad)}</strong></div>"
        f"</div>"
    )


def barra_proporcion_riesgo(bajo: int, medio: int, alto: int) -> None:
    total = bajo + medio + alto
    if total <= 0:
        return
    p_b = 100.0 * bajo / total
    p_m = 100.0 * medio / total
    p_a = 100.0 * alto / total
    st.html(
        "<div class='uci-prop-bar' title='Distribución por nivel de riesgo'>"
        f"<div style='width:{p_b:.2f}%;background:#2E8B57;'></div>"
        f"<div style='width:{p_m:.2f}%;background:#E08A1E;'></div>"
        f"<div style='width:{p_a:.2f}%;background:#C0392B;'></div>"
        "</div>"
    )


def tarjeta_factor_shap(titulo: str, items: list[tuple[str, str, str]], tipo: str = "aumenta") -> None:
    if tipo == "aumenta":
        acento, fondo, t_color = "#C0392B", "#FDF0EE", "#991B1B"
    else:
        acento, fondo, t_color = "#2E8B57", "#EEF8F2", "#166534"

    if not items:
        cuerpo = "<span style='color:#64748B;'>Ninguna variable desplazó el riesgo en esta dirección.</span>"
    else:
        lis = "".join(
            f"<li><strong>{escape(etq)}</strong> "
            f"<code style='background:#F1F5F9;padding:1px 5px;border-radius:4px;font-size:0.82rem;'>{escape(val)}</code>: "
            f"<strong style='color:{t_color};'>{escape(aporte)}</strong></li>"
            for etq, val, aporte in items
        )
        cuerpo = f"<ul>{lis}</ul>"

    st.html(
        f"<div class='uci-factor-card' style='--acento:{acento};--fondo:{fondo};--titulo-color:{t_color};'>"
        f"<div class='uci-factor-head'>{escape(titulo)}</div>"
        f"<div class='uci-factor-body'>{cuerpo}</div>"
        f"</div>"
    )


def tarjeta_reglas(titulo: str, items: list[tuple[str, str]], acento: str = "#0F6CBD", fondo: str = "#EEF5FC") -> None:
    t_color = "#0B5CAD" if acento == "#0F6CBD" else "#9A5507"
    lis = "".join(
        f"<li><strong>{escape(clave)}:</strong> {escape(texto)}</li>"
        for clave, texto in items
    )
    st.html(
        f"<div class='uci-factor-card' style='--acento:{acento};--fondo:{fondo};--titulo-color:{t_color};'>"
        f"<div class='uci-factor-head'>{escape(titulo)}</div>"
        f"<div class='uci-factor-body'><ul>{lis}</ul></div>"
        f"</div>"
    )


def tarjeta_limitacion(titulo: str, texto: str) -> None:
    st.html(
        "<div class='uci-limit-card'>"
        f"<div class='uci-limit-title'>{escape(titulo)}</div>"
        f"<div class='uci-limit-text'>{escape(texto)}</div>"
        "</div>"
    )


def franja_aviso(texto: str, etiqueta: str = "Alcance académico") -> None:
    st.html(
        f"<div class='uci-aviso'><strong>{escape(etiqueta)}:</strong> {escape(texto)}</div>"
    )


def badge_riesgo(nivel: str) -> None:
    color = _COLOR_BADGE_RIESGO.get(nivel, "gray")
    st.badge(f"Riesgo {nivel.lower()}", color=color)


def badge_alerta(alerta: bool) -> None:
    if alerta:
        st.badge("Con alerta", color="red")
    else:
        st.badge("Sin alerta", color="gray")
