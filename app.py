"""
app.py
=======
Punto de entrada de la interfaz Streamlit del Asistente Turístico de Jaén.
Flujo de pantallas:
  1. Bienvenida  → se muestra la primera vez en la sesión.
  2. Chat        → pantalla principal (ancho completo).
     - Si hay itinerario activo: layout 2 columnas (chat 60% + itinerario 40%).
Gestión del estado:
  - st.session_state.estado            → AgentState de LangGraph (persiste entre rerenders).
  - st.session_state.messages_display  → lista de dicts para renderizar el chat.
  - st.session_state.bienvenida_vista  → bool, controla qué pantalla mostrar.
  - st.session_state.ultima_latencia   → float, tiempo de la última respuesta.
Ejecutar:
  streamlit run app.py
"""
from __future__ import annotations
import time
import os
from pathlib import Path
import streamlit as st
from langchain_core.messages import HumanMessage
# ── Importar lógica del asistente ────────────────────────────────────
from agents.graph import app as grafo
from agents.state import estado_inicial
# ── Importar componentes de UI ────────────────────────────────────────
from components.chat import (
    render_welcome,
    render_messages,
    render_thinking,
    get_timestamp,
)
from components.itinerary import render_itinerary_panel
from components.sidebar import render_sidebar
# ────────────────────────────────────────────────────────────────────
# Configuración de la página
# ────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Jaén Assistant · TFG",
    page_icon="🏛️",
    layout="wide",
    initial_sidebar_state="expanded",
)
# ── Inyectar CSS personalizado ────────────────────────────────────────
def _load_css() -> None:
    css_path = Path(__file__).parent / "styles" / "main.css"
    if css_path.exists():
        with open(css_path, encoding="utf-8") as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)
_load_css()
# ────────────────────────────────────────────────────────────────────
# Inicialización del estado de sesión
# ────────────────────────────────────────────────────────────────────
def _init_session() -> None:
    """Inicializa las variables de sesión si no existen."""
    if "estado" not in st.session_state:
        st.session_state.estado = estado_inicial()
    if "messages_display" not in st.session_state:
        st.session_state.messages_display = []
    if "bienvenida_vista" not in st.session_state:
        st.session_state.bienvenida_vista = False
    if "ultima_latencia" not in st.session_state:
        st.session_state.ultima_latencia = None
_init_session()
# ────────────────────────────────────────────────────────────────────
# Helpers
# ────────────────────────────────────────────────────────────────────
def _hay_itinerario() -> bool:
    """True si el itinerario actual tiene al menos un día con actividades."""
    dias = st.session_state.estado.get("itinerario_actual", {}).get("dias", {})
    return bool(dias)
def _procesar_mensaje(entrada: str) -> None:
    """
    Añade el mensaje del usuario al estado, invoca el grafo y
    almacena la respuesta en messages_display.
    Parámetros
    ----------
    entrada : str
        Texto introducido por el usuario.
    """
    estado = st.session_state.estado
    # 1. Guardar el mensaje del usuario en la lista de display
    st.session_state.messages_display.append({
        "role":      "user",
        "content":   entrada,
        "timestamp": get_timestamp(),
    })
    # 2. Añadir al historial de LangGraph
    estado["messages"].append(HumanMessage(content=entrada))
    # 3. Invocar el grafo
    t0 = time.time()
    try:
        estado = grafo.invoke(estado)
        latencia = time.time() - t0
    except Exception as exc:
        latencia = time.time() - t0
        # Revertir el último HumanMessage para no contaminar el historial
        estado["messages"] = estado["messages"][:-1]
        st.session_state.messages_display.append({
            "role":      "assistant",
            "content":   f"⚠️ Ha ocurrido un error: {exc}",
            "intencion": "",
            "timestamp": get_timestamp(),
        })
        st.session_state.estado = estado
        st.session_state.ultima_latencia = latencia
        return
    # 4. Extraer la última respuesta del asistente
    mensajes_lg = estado.get("messages", [])
    respuesta   = mensajes_lg[-1].content if mensajes_lg else "Sin respuesta."
    intencion   = estado.get("intencion_detectada", "")
    st.session_state.messages_display.append({
        "role":      "assistant",
        "content":   respuesta,
        "intencion": intencion,
        "timestamp": get_timestamp(),
    })
    # 5. Actualizar el estado y la latencia
    st.session_state.estado          = estado
    st.session_state.ultima_latencia = latencia
# ────────────────────────────────────────────────────────────────────
# Sidebar (siempre visible)
# ────────────────────────────────────────────────────────────────────
render_sidebar(
    estado=st.session_state.estado,
    ultima_latencia=st.session_state.ultima_latencia,
)
# ────────────────────────────────────────────────────────────────────
# Pantalla de bienvenida
# ────────────────────────────────────────────────────────────────────
if not st.session_state.bienvenida_vista:
    render_welcome()
    st.stop()  # No renderiza nada más hasta que el usuario pulse "Comenzar"
# ────────────────────────────────────────────────────────────────────
# Header del chat
# ────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="app-header">
    <span style="font-size: 1.8rem;">🏛️</span>
    <div>
        <h1 style="font-family:'Playfair Display',serif; font-size:1.4rem;
                   color:#d4a853; margin:0;">Jaén Assistant</h1>
        <p style="font-size:0.75rem; color:#b8a898; margin:0;">
            Tu guía turístico inteligente · Pregúntame lo que quieras
        </p>
    </div>
</div>
""", unsafe_allow_html=True)
# ────────────────────────────────────────────────────────────────────
# Layout dinámico: 1 columna o 2 según si hay itinerario
# ────────────────────────────────────────────────────────────────────
hay_itinerario = _hay_itinerario()
if hay_itinerario:
    col_chat, col_plan = st.columns([6, 4], gap="large")
else:
    # Sin itinerario → chat ocupa todo el ancho
    col_chat = st.container()
    col_plan = None
# ────────────────────────────────────────────────────────────────────
# Columna / Área de chat
# ────────────────────────────────────────────────────────────────────
with col_chat:
    # Contenedor scrollable para los mensajes
    chat_area = st.container(height=420, border=False)
    with chat_area:
        if not st.session_state.messages_display:
            st.markdown("""
            <div style="text-align:center; margin-top: 60px; color: var(--cream-muted);">
                <div style="font-size: 2.5rem; margin-bottom: 12px;">🏛️</div>
                <div style="font-size: 0.95rem;">
                    ¡Hola! Soy tu asistente turístico de Jaén.<br>
                    Puedes preguntarme sobre <strong style="color:#d4a853">monumentos</strong>,
                    <strong style="color:#d4a853">gastronomía</strong>,
                    <strong style="color:#d4a853">historia</strong>,
                    o pedirme que cree un <strong style="color:#d4a853">itinerario</strong>.
                </div>
            </div>
            """, unsafe_allow_html=True)
        else:
            render_messages(st.session_state.messages_display)
    # Input del chat
    entrada = st.chat_input(
        "Pregúntame sobre Jaén, pide recomendaciones o planifica tu viaje…",
        key="chat_input",
    )
    if entrada:
        with chat_area:
            # Mostrar el mensaje del usuario inmediatamente
            st.markdown(f"""
            <div class="message-row user">
                <div>
                    <div class="bubble user">{entrada}</div>
                    <div class="msg-time" style="text-align:right">{get_timestamp()}</div>
                </div>
                <div class="avatar user">👤</div>
            </div>
            """, unsafe_allow_html=True)
            render_thinking()
        _procesar_mensaje(entrada)
        st.rerun()
# ────────────────────────────────────────────────────────────────────
# Panel de itinerario (solo si hay itinerario activo)
# ────────────────────────────────────────────────────────────────────
if hay_itinerario and col_plan is not None:
    with col_plan:
        render_itinerary_panel(st.session_state.estado["itinerario_actual"])