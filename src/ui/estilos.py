"""Estilos mínimos y componentes visuales reutilizables para toda la aplicación."""
import streamlit as st

_CSS_GLOBAL = """
<style>
.block-container {
    max-width: 1180px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}
.uci-kicker {
    font-size: 0.74rem;
    font-weight: 600;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: #526071;
    margin: 0 0 0.25rem 0;
}
.uci-titulo {
    font-size: 1.95rem;
    font-weight: 700;
    color: #182433;
    line-height: 1.2;
    margin: 0 0 0.45rem 0;
}
.uci-bajada {
    font-size: 0.98rem;
    color: #475569;
    max-width: 74ch;
    line-height: 1.5;
    margin: 0 0 1.25rem 0;
}
.uci-aviso {
    border-left: 3px solid #0F6CBD;
    background-color: #F8FAFC;
    padding: 0.85rem 1rem;
    border-radius: 0 0.5rem 0.5rem 0;
    color: #334155;
    font-size: 0.9rem;
    line-height: 1.5;
    margin: 0.75rem 0 1rem 0;
}
.uci-sidebar-meta {
    font-size: 0.82rem;
    color: #475569;
    line-height: 1.45;
}
</style>
"""

_COLOR_BADGE_RIESGO = {"Bajo": "green", "Medio": "orange", "Alto": "red"}


def aplicar_estilos() -> None:
    st.markdown(_CSS_GLOBAL, unsafe_allow_html=True)


def encabezado_pagina(kicker: str, titulo: str, bajada: str = "") -> None:
    partes = [
        f"<p class='uci-kicker'>{kicker}</p>",
        f"<h1 class='uci-titulo'>{titulo}</h1>",
    ]
    if bajada:
        partes.append(f"<p class='uci-bajada'>{bajada}</p>")
    st.markdown("\n".join(partes), unsafe_allow_html=True)


def franja_aviso(texto: str, etiqueta: str = "Alcance académico") -> None:
    st.markdown(
        f"<div class='uci-aviso'><strong>{etiqueta}:</strong> {texto}</div>",
        unsafe_allow_html=True,
    )


def badge_riesgo(nivel: str) -> None:
    color = _COLOR_BADGE_RIESGO.get(nivel, "gray")
    st.badge(f"Riesgo {nivel.lower()}", color=color)


def badge_alerta(alerta: bool) -> None:
    if alerta:
        st.badge("Con alerta", color="red")
    else:
        st.badge("Sin alerta", color="gray")
