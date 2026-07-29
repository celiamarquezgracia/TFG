"""
components/sidebar.py
======================
Renderizado del sidebar lateral de Streamlit.
Muestra:
  - Branding del asistente
  - Estado actual: destino, intención del último turno, latencia
  - Botón de reset de conversación
"""
from __future__ import annotations
import streamlit as st
_INTENT_LABELS: dict[str, str] = {
    "conversacion":          "💬 Conversación general",
    "pregunta_libre":        "📚 Base de conocimiento",
    "recomendacion_geo":     "📍 Recomendaciones geo",
    "planificar_itinerario": "📋 Planificación de itinerario",
    "":                      "—",
}
def render_sidebar(estado: dict, ultima_latencia: float | None = None) -> None:
    """
    Renderiza el sidebar con la información de estado del asistente.
    Parámetros
    ----------
    estado : dict
        El AgentState actual (st.session_state.estado).
    ultima_latencia : float | None
        Tiempo en segundos de la última invocación al grafo.
    """
    with st.sidebar:
        # ── Branding ──────────────────────────────────────────────
        st.markdown("""
        <div style="text-align:center; padding: 16px 0 8px;">
            <div style="font-size: 2.5rem;">🏛️</div>
            <div class="sidebar-title" style="text-align:center; margin-top:6px;">
                Jaén Assistant
            </div>
            <div style="font-size: 0.72rem; color: var(--cream-muted); text-align:center;">
                Asistente turístico inteligente
            </div>
        </div>
        <hr class="gold-divider">
        """, unsafe_allow_html=True)
        st.markdown("**Estado de la sesión**")
        # ── Destino ───────────────────────────────────────────────
        destino = estado.get("destino", "Jaén")
        st.markdown(f"""
        <div class="sidebar-stat">
            <div class="label">Destino activo</div>
            <div class="value">🗺️ {destino}</div>
        </div>
        """, unsafe_allow_html=True)
        # ── Última intención ──────────────────────────────────────
        intencion = estado.get("intencion_detectada", "")
        label_intent = _INTENT_LABELS.get(intencion, intencion or "—")
        st.markdown(f"""
        <div class="sidebar-stat">
            <div class="label">Última intención</div>
            <div class="value">{label_intent}</div>
        </div>
        """, unsafe_allow_html=True)
        # ── Nº de mensajes ────────────────────────────────────────
        n_msgs = len(estado.get("messages", []))
        st.markdown(f"""
        <div class="sidebar-stat">
            <div class="label">Mensajes en sesión</div>
            <div class="value">📩 {n_msgs}</div>
        </div>
        """, unsafe_allow_html=True)
        # ── Última latencia ───────────────────────────────────────
        if ultima_latencia is not None:
            latencia_str = f"{ultima_latencia:.2f}s"
            st.markdown(f"""
            <div class="sidebar-stat">
                <div class="label">Tiempo de respuesta</div>
                <div class="value">⏱️ {latencia_str}</div>
            </div>
            """, unsafe_allow_html=True)
        # ── Itinerario activo ─────────────────────────────────────
        dias = estado.get("itinerario_actual", {}).get("dias", {})
        if dias:
            n_dias = len(dias)
            st.markdown(f"""
            <div class="sidebar-stat">
                <div class="label">Itinerario activo</div>
                <div class="value">📋 {n_dias} día{"s" if n_dias != 1 else ""} planificado{"s" if n_dias != 1 else ""}</div>
            </div>
            """, unsafe_allow_html=True)
        st.markdown('<hr class="gold-divider">', unsafe_allow_html=True)
        # ── Reset ─────────────────────────────────────────────────
        st.markdown("**Acciones**")
        if st.button("🔄 Nueva conversación", key="btn_reset", use_container_width=True):
            _reset_session()
            st.rerun()
        st.markdown("""
        <div style="margin-top: 32px; font-size: 0.7rem; color: var(--cream-muted); text-align:center; line-height:1.5;">
            TFG · Universidad de Jaén<br>
            Sistema multi-agente con LangGraph
        </div>
        """, unsafe_allow_html=True)
def _reset_session() -> None:
    """Reinicia el estado completo de la sesión."""
    from agents.state import estado_inicial
    st.session_state.estado             = estado_inicial()
    st.session_state.messages_display   = []
    st.session_state.ultima_latencia    = None
    st.session_state.bienvenida_vista   = False