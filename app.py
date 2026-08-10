"""
app.py
======
Interfaz web del Asistente Turístico de Jaén.

Ejecutar desde la raíz del proyecto:
    streamlit run app.py

Flujo de un turno
-----------------
  1. El usuario escribe (o pulsa una sugerencia) → el texto se guarda en
     'pendiente' y se fuerza un rerun.
  2. En ese rerun se pinta el historial, el mensaje del usuario y el
     indicador de progreso. Así el mensaje aparece al instante, sin esperar
     a que responda el modelo.
  3. Se recorre el grafo con 'stream', actualizando el indicador con el nodo
     que se está ejecutando en cada momento.
  4. Se guarda la respuesta y se refresca la vista.

Estado de sesión
----------------
  estado           → AgentState de LangGraph (persiste entre rerenders).
  mensajes         → historial para pintar, con metadatos por respuesta.
  pendiente        → mensaje del usuario aún sin procesar.
  ultima_latencia  → duración del último turno, en segundos.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage

from agents.graph import app as grafo
from agents.state import estado_inicial
from components.chat import (
    html_trabajando,
    marca_temporal,
    render_estado_vacio,
    render_historial,
    render_topbar,
)
from components.itinerary import render_panel_itinerario
from components.sidebar import render_sidebar

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuración de la página
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Guía de Jaén",
    page_icon="🏛️",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _cargar_css() -> None:
    """Inyecta la hoja de estilos del proyecto."""
    ruta = Path(__file__).parent / "styles" / "main.css"
    if ruta.exists():
        st.markdown(
            f"<style>{ruta.read_text(encoding='utf-8')}</style>",
            unsafe_allow_html=True,
        )


def _iniciar_sesion() -> None:
    """Crea las variables de sesión la primera vez."""
    valores = {
        "estado":          estado_inicial,
        "mensajes":        list,
        "pendiente":       lambda: None,
        "ultima_latencia": lambda: None,
    }
    for clave, generador in valores.items():
        if clave not in st.session_state:
            st.session_state[clave] = generador()


@st.cache_data(show_spinner=False)
def _documentos_indexados() -> int | None:
    """
    Número de fragmentos disponibles en ChromaDB.

    Se cachea porque solo sirve de sello informativo y no cambia durante la
    sesión. Si la base no está accesible se omite el dato en vez de fallar.
    """
    try:
        from services.motor_busqueda_geo import _get_coleccion

        return _get_coleccion().count()
    except Exception as exc:
        logger.warning("[UI] No se pudo leer el tamaño de la colección: %s", exc)
        return None


# ---------------------------------------------------------------------------
# Ejecución del grafo
# ---------------------------------------------------------------------------

# Tras ejecutarse el router ya se conoce la intención: con ella se anticipa
# qué agente va a trabajar a continuación, para que el indicador cuente lo
# que está pasando en ese instante y no lo que acaba de terminar.
_NODO_POR_INTENCION: dict[str, str] = {
    "pregunta_libre":        "knowledge",
    "recomendacion_geo":     "geo",
    "planificar_itinerario": "itinerary",
}


def _paso_siguiente(nodo: str, actualizacion: dict) -> str | None:
    """
    Traduce el nodo recién terminado al que se ejecutará después.

    Parámetros
    ----------
    nodo : str
        Nodo que acaba de emitir su actualización.
    actualizacion : dict
        Campos del estado que ha devuelto ese nodo.

    Retorna
    -------
    str | None
        Nodo que viene a continuación, o None si el turno ha terminado.
    """
    if nodo == "router":
        intencion = (actualizacion or {}).get("intencion_detectada", "")
        return _NODO_POR_INTENCION.get(intencion)

    if nodo == "itinerary":
        return "validator"

    return None


def _ejecutar_grafo(estado: dict, hueco) -> dict:
    """
    Recorre el grafo mostrando el progreso paso a paso.

    Se usa 'stream' en modo doble: 'updates' da el nombre de cada nodo que
    termina (para el indicador) y 'values' el estado completo tras cada paso
    (del que se toma el último como resultado final).

    Si el streaming fallara por cualquier motivo, se recurre a 'invoke', que
    es equivalente pero sin retroalimentación visual.

    Parámetros
    ----------
    estado : dict   Estado de entrada del grafo.
    hueco  : st.empty()  Contenedor donde se pinta el indicador.

    Retorna
    -------
    dict  Estado final del grafo.
    """
    final: dict | None = None

    try:
        for modo, fragmento in grafo.stream(
            estado, stream_mode=["updates", "values"]
        ):
            if modo == "updates":
                for nodo, actualizacion in fragmento.items():
                    siguiente = _paso_siguiente(nodo, actualizacion)
                    if siguiente:
                        hueco.markdown(
                            html_trabajando(siguiente), unsafe_allow_html=True
                        )
            elif modo == "values":
                final = fragmento

    except Exception as exc:
        logger.warning("[UI] Streaming no disponible (%s). Se usa invoke().", exc)
        final = None

    if final is None:
        final = grafo.invoke(estado)

    return final


def _ultima_respuesta(mensajes) -> str:
    """
    Devuelve el contenido del último mensaje del asistente.

    Parámetros
    ----------
    mensajes : list  Historial de mensajes del grafo.

    Retorna
    -------
    str  Texto de la última respuesta, o un aviso si no hay ninguna.
    """
    for mensaje in reversed(mensajes):
        if isinstance(mensaje, AIMessage):
            return mensaje.content
    return "Sin respuesta."


def _procesar(entrada: str, hueco) -> None:
    """
    Añade el mensaje del usuario, ejecuta el grafo y guarda la respuesta.

    Parámetros
    ----------
    entrada : str   Texto escrito por el usuario.
    hueco   : st.empty()  Contenedor del indicador de progreso.
    """
    estado = st.session_state.estado
    estado["messages"].append(HumanMessage(content=entrada))

    inicio = time.time()

    try:
        estado = _ejecutar_grafo(estado, hueco)
        latencia = time.time() - inicio

    except Exception as exc:
        logger.error("[UI] Error al ejecutar el grafo: %s", exc)
        # Se retira la pregunta para no dejar el historial descuadrado
        estado["messages"] = estado["messages"][:-1]
        st.session_state.estado = estado
        st.session_state.ultima_latencia = time.time() - inicio
        st.session_state.mensajes.append({
            "role": "assistant",
            "content": (
                "No he podido completar la consulta. Puede que el servidor de "
                "modelos no esté respondiendo ahora mismo. Inténtalo de nuevo "
                f"en un momento.\n\n*Detalle técnico: {exc}*"
            ),
            "intencion": "",
            "timestamp": marca_temporal(),
        })
        return

    # Se busca hacia atrás el último mensaje del ASISTENTE, no el último de la
    # lista. El aviso del itinerario se emite con un id fijo para que el
    # validador sustituya al del planificador en vez de duplicarlo, y
    # 'add_messages' sustituye el mensaje EN LA POSICIÓN QUE YA OCUPABA. Así
    # que desde el segundo turno de itinerario en adelante la lista acaba en la
    # pregunta del turista, y coger el último elemento le devolvía su propio
    # mensaje como respuesta: pedías "añade también el sábado", el sábado se
    # añadía en el panel, y el chat contestaba "añade también el sábado".
    respuesta = _ultima_respuesta(estado.get("messages", []))

    st.session_state.mensajes.append({
        "role":      "assistant",
        "content":   respuesta,
        "intencion": estado.get("intencion_detectada", ""),
        "fuentes":   list(estado.get("contexto_recuperado") or []),
        "latencia":  latencia,
        "timestamp": marca_temporal(),
    })

    st.session_state.estado = estado
    st.session_state.ultima_latencia = latencia


# ---------------------------------------------------------------------------
# Composición de la página
# ---------------------------------------------------------------------------

_cargar_css()
_iniciar_sesion()

n_documentos = _documentos_indexados()

render_sidebar(
    estado=st.session_state.estado,
    ultima_latencia=st.session_state.ultima_latencia,
    n_documentos=n_documentos,
)

render_topbar(n_documentos)

# El campo de entrada se declara siempre: Streamlit lo ancla al pie.
escrito = st.chat_input("Escribe tu pregunta sobre Jaén…", key="jn-input")

hay_conversacion = bool(st.session_state.mensajes or st.session_state.pendiente)
tiene_itinerario = bool(
    (st.session_state.estado.get("itinerario_actual") or {}).get("dias")
)

# -- Portada: solo cuando no se ha hablado todavía ---------------------------
# La portada se ancla en un st.empty() y se vacía de forma EXPLÍCITA en cuanto
# hay conversación. Con un simple 'if' no bastaba: Streamlit no retira los
# elementos que dejan de emitirse hasta que el script termina, y el script se
# queda bloqueado decenas de segundos más abajo, dentro de 'jn-scroll',
# esperando al grafo. Durante esa espera la portada seguía ocupando su altura
# (atenuada) y empujaba la primera pregunta fuera de la pantalla, obligando a
# desplazarse a mano para verla.
portada = st.empty()

sugerido: str | None = None
if hay_conversacion:
    portada.empty()
else:
    with portada.container():
        sugerido = render_estado_vacio()

# -- Reparto del ancho: el plan de viaje solo ocupa sitio si existe ----------
if hay_conversacion and tiene_itinerario:
    col_chat, col_plan = st.columns([1.5, 1], gap="large")
else:
    col_chat, col_plan = st.container(), None

if hay_conversacion:
    with col_chat:
        # Contenedor con desplazamiento propio y anclado al último mensaje.
        with st.container(key="jn-scroll", height=520, border=False, autoscroll=True):
            render_historial(st.session_state.mensajes)

            # La pregunta ya está en 'mensajes', así que aquí solo falta
            # el indicador de que se está trabajando en la respuesta.
            if st.session_state.pendiente:
                hueco = st.empty()
                hueco.markdown(html_trabajando(), unsafe_allow_html=True)

                _procesar(st.session_state.pendiente, hueco)

                hueco.empty()
                st.session_state.pendiente = None
                st.rerun()

    if tiene_itinerario and col_plan is not None:
        with col_plan:
            render_panel_itinerario(st.session_state.estado["itinerario_actual"])

# -- Nueva entrada: se guarda y se refresca para pintarla de inmediato -------
entrada = escrito or sugerido
if entrada and not st.session_state.pendiente:
    st.session_state.mensajes.append({
        "role":      "user",
        "content":   entrada,
        "timestamp": marca_temporal(),
    })
    st.session_state.pendiente = entrada
    st.rerun()
