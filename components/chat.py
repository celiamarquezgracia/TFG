from __future__ import annotations
import streamlit as st
from datetime import datetime


_INTENT_CONFIG: dict[str, tuple[str, str]] = {
    "conversacion":          ("💬", "Conversación general"),
    "pregunta_libre":        ("📚", "Base de conocimiento"),
    "recomendacion_geo":     ("📍", "Recomendaciones cercanas"),
    "planificar_itinerario": ("📋", "Planificando itinerario"),
}
_INTENT_CSS_CLASS: dict[str, str] = {
    "conversacion":          "conversacion",
    "pregunta_libre":        "pregunta_libre",
    "recomendacion_geo":     "recomendacion",
    "planificar_itinerario": "itinerario",
}
def render_welcome() -> None:
    """
    Muestra la pantalla de bienvenida.
    Incluye título, descripción, chips de funcionalidades y botón de inicio.
    """
    st.markdown("""
    <div class="welcome-container">
        <div class="welcome-badge">✦ Asistente Turístico · TFG</div>
        <h1 class="welcome-title">
            Descubre<br><span>Jaén</span>
        </h1>
        <p class="welcome-subtitle">
            Tu guía turístico inteligente. Pregúntame sobre monumentos,
            gastronomía, historia o pídeme un plan de viaje a medida.
        </p>
        <div class="welcome-features">
            <div class="feature-chip">📚 Base de conocimiento local</div>
            <div class="feature-chip">📍 Recomendaciones por ubicación</div>
            <div class="feature-chip">📋 Itinerarios personalizados</div>
            <div class="feature-chip">💬 Conversación natural</div>
        </div>
    </div>
    """, unsafe_allow_html=True)
    # Botón centrado
    col_l, col_c, col_r = st.columns([2, 1, 2])
    with col_c:
        if st.button("Comenzar →", key="btn_start", use_container_width=True):
            st.session_state.bienvenida_vista = True
            st.rerun()
def _badge_intencion(intencion: str) -> str:
    """Devuelve el HTML del badge de intención detectada."""
    icono, label = _INTENT_CONFIG.get(intencion, ("🤖", intencion))
    css_class = _INTENT_CSS_CLASS.get(intencion, "conversacion")
    return (
        f'<span class="intent-badge {css_class}">'
        f'{icono} {label}'
        f'</span>'
    )
def render_messages(messages_display: list[dict]) -> None:
    """
    Renderiza todas las burbujas de conversación.
    Parámetros
    ----------
    messages_display : list[dict]
        Lista de diccionarios con las claves:
          - role: "user" | "assistant"
          - content: str (texto del mensaje)
          - intencion: str (opcional, solo en mensajes del asistente)
          - timestamp: str (hora HH:MM)
    """
    for msg in messages_display:
        role = msg["role"]
        content = msg.get("content", "")
        intencion = msg.get("intencion", "")
        timestamp = msg.get("timestamp", "")
        if role == "user":
            st.markdown(f"""
            <div class="message-row user">
                <div>
                    <div class="bubble user">{content}</div>
                    <div class="msg-time" style="text-align:right">{timestamp}</div>
                </div>
                <div class="avatar user">👤</div>
            </div>
            """, unsafe_allow_html=True)
        else:
            badge_html = _badge_intencion(intencion) if intencion else ""
            st.markdown(f"""
            <div class="message-row bot">
                <div class="avatar bot">🏛️</div>
                <div>
                    <div class="bubble bot">{content}</div>
                    {badge_html}
                    <div class="msg-time">{timestamp}</div>
                </div>
            </div>
            """, unsafe_allow_html=True)
def render_thinking() -> None:
    """Muestra el indicador animado de 'Pensando...' mientras el grafo procesa."""
    st.markdown("""
    <div class="message-row bot">
        <div class="avatar bot">🏛️</div>
        <div class="thinking-indicator">
            <div class="dot-pulse">
                <span></span><span></span><span></span>
            </div>
            Pensando&hellip;
        </div>
    </div>
    """, unsafe_allow_html=True)
def get_timestamp() -> str:
    """Devuelve la hora actual en formato HH:MM."""
    return datetime.now().strftime("%H:%M")