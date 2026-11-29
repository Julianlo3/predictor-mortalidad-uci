"""Ilustraciones y diagramas SVG vectoriales limpios para la interfaz clínica-académica."""


def svg_marca_sidebar() -> str:
    """Monograma clínico minimalista para la cabecera de la barra lateral."""
    return """
    <div class="uci-sidebar-brand">
      <svg width="36" height="36" viewBox="0 0 36 36" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
        <rect width="36" height="36" rx="9" fill="url(#brandGrad)"/>
        <path d="M5.5 18.5H11.5L14.2 11.2L17.8 24.8L20.8 15.2L23.2 18.5H30.5"
              stroke="#FFFFFF" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>
        <circle cx="29.5" cy="18.5" r="2" fill="#7DD3FC"/>
        <defs>
          <linearGradient id="brandGrad" x1="0" y1="0" x2="36" y2="36" gradientUnits="userSpaceOnUse">
            <stop stop-color="#0A3666"/>
            <stop offset="1" stop-color="#0F6CBD"/>
          </linearGradient>
        </defs>
      </svg>
      <div>
        <div class="uci-brand-title">Predictor UCI</div>
        <div class="uci-brand-sub">Universidad del Cauca</div>
      </div>
    </div>
    """


def svg_ilustracion_uci() -> str:
    """Ilustración vectorial minimalista de monitor horario 0–48 h para el encabezado de Inicio."""
    return """
    <svg viewBox="0 0 286 142" width="100%" style="max-width:286px;display:block;" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
      <rect x="2" y="2" width="282" height="138" rx="12" fill="rgba(255,255,255,0.09)" stroke="rgba(255,255,255,0.22)" stroke-width="1.2"/>
      <line x1="18" y1="36" x2="268" y2="36" stroke="rgba(255,255,255,0.14)" stroke-width="1"/>
      <line x1="18" y1="68" x2="268" y2="68" stroke="rgba(255,255,255,0.10)" stroke-dasharray="3 4" stroke-width="1"/>
      <line x1="18" y1="100" x2="268" y2="100" stroke="rgba(255,255,255,0.14)" stroke-width="1"/>
      <rect x="196" y="36" width="72" height="64" fill="rgba(125,211,252,0.14)"/>
      <text x="18" y="24" fill="rgba(255,255,255,0.88)" font-family="sans-serif" font-size="10.5" font-weight="600">MONITOREO HORARIO · 0 – 48 H</text>
      <circle cx="260" cy="20" r="4" fill="#6EE7B7"/>
      <path d="M18 72 L46 72 L56 54 L66 86 L76 66 L104 68 L118 46 L130 88 L142 64 L172 64 L184 50 L196 82 L212 58 L234 62 L248 48 L266 54"
            stroke="#7DD3FC" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"/>
      <circle cx="56" cy="54" r="3.2" fill="#FFFFFF"/>
      <circle cx="118" cy="46" r="3.2" fill="#FFFFFF"/>
      <circle cx="196" cy="82" r="3.2" fill="#FDE68A"/>
      <circle cx="248" cy="48" r="3.8" fill="#6EE7B7" stroke="#0A3666" stroke-width="1.2"/>
      <text x="200" y="95" fill="rgba(255,255,255,0.82)" font-family="sans-serif" font-size="9">Últ. 12 h</text>
      <text x="18" y="122" fill="rgba(255,255,255,0.78)" font-family="sans-serif" font-size="9.5">0 h</text>
      <text x="130" y="122" fill="rgba(255,255,255,0.78)" font-family="sans-serif" font-size="9.5">24 h</text>
      <text x="246" y="122" fill="rgba(255,255,255,0.92)" font-family="sans-serif" font-size="9.5" font-weight="600">48 h</text>
    </svg>
    """


def svg_escala_umbrales() -> str:
    """Escala visual SVG 0–100 % con los 3 tramos de riesgo y el marcador de alerta en 14,2 %."""
    return """
    <svg viewBox="0 0 560 84" width="100%" style="display:block;margin:0.25rem 0 0.6rem 0;" fill="none" xmlns="http://www.w3.org/2000/svg" aria-label="Escala de umbrales de riesgo">
      <text x="14" y="16" fill="#2E8B57" font-family="sans-serif" font-size="11.5" font-weight="700">Bajo (&lt; 10 %)</text>
      <text x="122" y="16" fill="#C47412" font-family="sans-serif" font-size="11.5" font-weight="700">Medio (10 – 30 %)</text>
      <text x="340" y="16" fill="#C0392B" font-family="sans-serif" font-size="11.5" font-weight="700">Alto (≥ 30 %)</text>
      <rect x="12" y="26" width="53.6" height="22" rx="5" fill="#2E8B57" fill-opacity="0.22" stroke="#2E8B57" stroke-width="1.2"/>
      <rect x="65.6" y="26" width="107.2" height="22" fill="#E08A1E" fill-opacity="0.22" stroke="#E08A1E" stroke-width="1.2"/>
      <rect x="172.8" y="26" width="375.2" height="22" rx="5" fill="#C0392B" fill-opacity="0.20" stroke="#C0392B" stroke-width="1.2"/>
      <line x1="88.1" y1="20" x2="88.1" y2="57" stroke="#182433" stroke-width="2" stroke-dasharray="3 2"/>
      <circle cx="88.1" cy="37" r="4" fill="#182433"/>
      <text x="12" y="72" fill="#64748B" font-family="sans-serif" font-size="10">0 %</text>
      <text x="74" y="72" fill="#182433" font-family="sans-serif" font-size="10.5" font-weight="700">Alerta: 14,2 %</text>
      <text x="163" y="72" fill="#64748B" font-family="sans-serif" font-size="10">30 %</text>
      <text x="520" y="72" fill="#64748B" font-family="sans-serif" font-size="10">100 %</text>
    </svg>
    """


def svg_flujo_pipeline() -> str:
    """Diagrama horizontal SVG de 4 etapas: entrada horaria → limpieza → 158 características → riesgo y SHAP."""
    return """
    <svg viewBox="0 0 920 128" width="100%" style="display:block;margin:0.35rem 0 0.75rem 0;" fill="none" xmlns="http://www.w3.org/2000/svg" aria-label="Flujo de procesamiento de variables">
      <!-- Paso 1 -->
      <rect x="4" y="10" width="204" height="108" rx="10" fill="#EEF5FC" stroke="#B7D4F0" stroke-width="1.3"/>
      <rect x="4" y="10" width="204" height="6" rx="3" fill="#0F6CBD"/>
      <text x="20" y="38" fill="#0B5CAD" font-family="sans-serif" font-size="11" font-weight="700">1. ENTRADA HORARIA</text>
      <text x="20" y="60" fill="#182433" font-family="sans-serif" font-size="13.5" font-weight="700">Series de 0 a 48 h</text>
      <text x="20" y="81" fill="#475569" font-family="sans-serif" font-size="11.5">Formulario manual o CSV</text>
      <text x="20" y="98" fill="#475569" font-family="sans-serif" font-size="11.5">(18 columnas MIMIC-III)</text>

      <!-- Flecha 1 -->
      <path d="M214 64 H234 M228 58 L235 64 L228 70" stroke="#0F6CBD" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>

      <!-- Paso 2 -->
      <rect x="240" y="10" width="204" height="108" rx="10" fill="#FEF6EB" stroke="#F3D2A2" stroke-width="1.3"/>
      <rect x="240" y="10" width="204" height="6" rx="3" fill="#E08A1E"/>
      <text x="256" y="38" fill="#B5680B" font-family="sans-serif" font-size="11" font-weight="700">2. LIMPIEZA CLÍNICA</text>
      <text x="256" y="60" fill="#182433" font-family="sans-serif" font-size="13.5" font-weight="700">Control fisiológico</text>
      <text x="256" y="81" fill="#475569" font-family="sans-serif" font-size="11.5">Límites válidos, PAS ≥ PAD,</text>
      <text x="256" y="98" fill="#475569" font-family="sans-serif" font-size="11.5">edad ajustada a 90 años</text>

      <!-- Flecha 2 -->
      <path d="M450 64 H470 M464 58 L471 64 L464 70" stroke="#0F6CBD" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>

      <!-- Paso 3 -->
      <rect x="476" y="10" width="204" height="108" rx="10" fill="#EEF5FC" stroke="#B7D4F0" stroke-width="1.3"/>
      <rect x="476" y="10" width="204" height="6" rx="3" fill="#0B5CAD"/>
      <text x="492" y="38" fill="#0B5CAD" font-family="sans-serif" font-size="11" font-weight="700">3. CÁLCULO INTERNO</text>
      <text x="492" y="60" fill="#182433" font-family="sans-serif" font-size="13.5" font-weight="700">158 características</text>
      <text x="492" y="81" fill="#475569" font-family="sans-serif" font-size="11.5">Agregados 48 h, últimas 12 h,</text>
      <text x="492" y="98" fill="#475569" font-family="sans-serif" font-size="11.5">complejidad y faltantes</text>

      <!-- Flecha 3 -->
      <path d="M686 64 H706 M700 58 L707 64 L700 70" stroke="#0F6CBD" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>

      <!-- Paso 4 -->
      <rect x="712" y="10" width="204" height="108" rx="10" fill="#EEF8F2" stroke="#B5DFC7" stroke-width="1.3"/>
      <rect x="712" y="10" width="204" height="6" rx="3" fill="#2E8B57"/>
      <text x="728" y="38" fill="#216E43" font-family="sans-serif" font-size="11" font-weight="700">4. ESTIMACIÓN Y EXPLICACIÓN</text>
      <text x="728" y="60" fill="#182433" font-family="sans-serif" font-size="13.5" font-weight="700">Riesgo calibrado + SHAP</text>
      <text x="728" y="81" fill="#475569" font-family="sans-serif" font-size="11.5">Probabilidad, nivel, alerta</text>
      <text x="728" y="98" fill="#475569" font-family="sans-serif" font-size="11.5">y aportes por señal clínica</text>
    </svg>
    """
