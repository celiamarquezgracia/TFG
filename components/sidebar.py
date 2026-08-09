"""
components/sidebar.py
=====================
Barra lateral: identidad, estado de la sesión y acciones.

Hace de panel de instrumentos del sistema multi-agente. Más allá de lo
estético, sirve para defender el proyecto: muestra qué ruta del grafo se ha
activado en el último turno y cuánto ha tardado, que es justo lo que
interesa observar al probar el asistente.
"""

from __future__ import annotations

import html

import streamlit as st

# Intención del router → texto legible
_INTENCION: dict[str, str] = {
    "conversacion":          "Conversación",
    "pregunta_libre":        "Base de conocimiento",
    "recomendacion_geo":     "Búsqueda por cercanía",
    "planificar_itinerario": "Planificación",
}


def _esc(texto) -> str:
    """Escapa el texto insertado en el HTML de la barra lateral."""
    return html.escape(str(texto), quote=False)


def _fila(clave: str, valor: str) -> str:
    """Devuelve el HTML de una fila clave/valor."""
    return (
        f'<div class="jn-stat"><span class="jn-stat-k">{_esc(clave)}</span>'
        f'<span class="jn-stat-v">{_esc(valor)}</span></div>'
    )


def render_sidebar(
    estado: dict,
    ultima_latencia: float | None = None,
    n_documentos: int | None = None,
) -> None:
    """
    Dibuja la barra lateral completa.

    Parámetros
    ----------
    estado : dict
        AgentState actual de la sesión.
    ultima_latencia : float | None
        Segundos que tardó la última invocación del grafo.
    n_documentos : int | None
        Documentos indexados en ChromaDB.
    """
    with st.sidebar:
        # -- Identidad -------------------------------------------------------
        st.markdown(
            """
            <div class="jn-side-brand">Guía de <em>Jaén</em></div>
            <div class="jn-side-tag">
              Asistente conversacional sobre el patrimonio, la mesa y el
              callejero de la ciudad.
            </div>
            """,
            unsafe_allow_html=True,
        )

        # -- Estado de la sesión ---------------------------------------------
        st.markdown('<div class="jn-side-h">Sesión</div>', unsafe_allow_html=True)

        filas: list[str] = [_fila("Destino", estado.get("destino", "Jaén"))]

        intencion = estado.get("intencion_detectada", "")
        filas.append(_fila("Última intención", _INTENCION.get(intencion, "—")))

        # Cada turno son dos mensajes (pregunta y respuesta)
        n_mensajes = len(estado.get("messages", []))
        filas.append(_fila("Turnos", str(n_mensajes // 2)))

        if ultima_latencia is not None:
            filas.append(_fila("Última respuesta", f"{ultima_latencia:.1f} s"))

        dias = (estado.get("itinerario_actual") or {}).get("dias", {})
        if dias:
            filas.append(
                _fila("Itinerario", f"{len(dias)} día{'s' if len(dias) != 1 else ''}")
            )

        st.markdown("".join(filas), unsafe_allow_html=True)

        # -- Fuente de los datos ---------------------------------------------
        if n_documentos:
            st.markdown(
                '<div class="jn-side-h">Base documental</div>', unsafe_allow_html=True
            )
            st.markdown(
                _fila("Fragmentos", f"{n_documentos:,}".replace(",", ".")),
                unsafe_allow_html=True,
            )

        # -- Acciones ---------------------------------------------------------
        st.markdown('<div class="jn-side-h">Acciones</div>', unsafe_allow_html=True)
        if st.button("Nueva conversación", key="jn-reset", use_container_width=True):
            _reiniciar_sesion()
            st.rerun()

        # El volcado de los chunks recuperados dejó de salir en la
        # conversación —queda a medio camino entre una cita y una consola— pero
        # sigue disponible aquí: es la prueba de que la respuesta viene de la
        # base documental y no del modelo, y eso hay que poder enseñarlo al
        # defender el trabajo. Apagado por defecto.
        st.toggle(
            "Ver fragmentos recuperados",
            key="jn-ver-fragmentos",
            help=(
                "Muestra bajo cada respuesta los fragmentos exactos de la base "
                "documental con los que se ha construido."
            ),
        )

        # -- Pie ---------------------------------------------------------------
        st.markdown(
            """
            <div class="jn-side-foot">
              Trabajo Fin de Grado · Universidad de Jaén<br>
              Sistema multi-agente con LangGraph sobre recuperación
              geo-semántica.
            </div>
            """,
            unsafe_allow_html=True,
        )


def _reiniciar_sesion() -> None:
    """Devuelve la sesión a su estado inicial."""
    from agents.state import estado_inicial

    st.session_state.estado = estado_inicial()
    st.session_state.mensajes = []
    st.session_state.ultima_latencia = None
    st.session_state.pendiente = None
