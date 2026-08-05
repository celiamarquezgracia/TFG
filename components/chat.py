"""
components/chat.py
==================
Renderizado de la conversación.

Decisión de diseño importante
-----------------------------
El texto del asistente se pinta con 'st.markdown(...)' SIN 'unsafe_allow_html'.
La versión anterior lo incrustaba dentro de un <div> propio, y eso tenía dos
consecuencias malas: el Markdown que genera el LLM (negritas, listas, títulos)
se veía literal — con los asteriscos a la vista — y cualquier '<' del texto
podía romper la maqueta. Al delegar en Markdown se resuelven ambas y además
se escapa el HTML por defecto, así que el contenido del modelo no puede
inyectar marcado en la página.

El "envoltorio" visual de cada mensaje se consigue con 'st.container(key=...)',
que Streamlit traduce a una clase '.st-key-<key>' sobre la que engancha el CSS.
Es más estable que depender de las clases internas de Streamlit.
"""

from __future__ import annotations

import html
from datetime import datetime

import streamlit as st

from services.limpieza_texto import extraer_nombre_entidad, mismo_sitio

# ---------------------------------------------------------------------------
# Etiquetas de presentación
# ---------------------------------------------------------------------------

# Intención detectada por el router → (clase CSS, texto legible)
_INTENCION: dict[str, tuple[str, str]] = {
    "conversacion":          ("conversacion",   "Conversación"),
    "pregunta_libre":        ("pregunta_libre", "Base de conocimiento"),
    "recomendacion_geo":     ("recomendacion",  "Búsqueda por cercanía"),
    "planificar_itinerario": ("itinerario",     "Planificación"),
}

# Nodo del grafo en ejecución → (paso, matiz). Se muestra mientras se espera.
_PASOS_NODO: dict[str, tuple[str, str]] = {
    "router":    ("Interpretando tu mensaje",        "decidiendo qué agente responde"),
    "knowledge": ("Consultando la base de conocimiento", "buscando entre los textos sobre Jaén"),
    "geo":       ("Buscando lugares cercanos",       "ordenando por distancia real"),
    "itinerary": ("Diseñando el itinerario",         "encajando visitas, comidas y horarios"),
    "validator": ("Revisando el plan",               "comprobando horarios y duraciones"),
}

_PASO_INICIAL = ("Pensando", "preparando la consulta")

# Preguntas de arranque. Cubren a propósito las cuatro rutas del grafo.
SUGERENCIAS: list[str] = [
    "¿Qué historia tiene la Catedral de Jaén?",
    "Recomiéndame un sitio para cenar cerca del centro",
    "Organízame un fin de semana en Jaén",
    "¿Qué son los Baños Árabes?",
]


# ---------------------------------------------------------------------------
# Utilidades
# ---------------------------------------------------------------------------

def marca_temporal() -> str:
    """Devuelve la hora actual en formato HH:MM."""
    return datetime.now().strftime("%H:%M")


def _esc(texto: str) -> str:
    """Escapa el texto que se inserta en bloques HTML propios."""
    return html.escape(str(texto), quote=False)


def _resumir(texto: str, limite: int = 260) -> str:
    """Recorta un fragmento largo por el último espacio antes del límite."""
    texto = " ".join(str(texto).split())
    if len(texto) <= limite:
        return texto
    corte = texto[:limite].rsplit(" ", 1)[0]
    return f"{corte}…"


# ---------------------------------------------------------------------------
# Cabecera y estado vacío
# ---------------------------------------------------------------------------

def render_topbar(n_documentos: int | None = None) -> None:
    """
    Dibuja la cabecera fija de la aplicación.

    Parámetros
    ----------
    n_documentos : int | None
        Número de documentos indexados en ChromaDB. Si se indica, se muestra
        como sello de procedencia de las respuestas.
    """
    sello = (
        f"{n_documentos} documentos sobre la ciudad"
        if n_documentos
        else "Guía conversacional"
    )
    st.markdown(
        f"""
        <div class="jn-topbar">
          <div class="jn-wordmark">
            <span class="jn-rule"><i></i><i></i><i></i></span>Guía de <em>Jaén</em>
          </div>
          <div class="jn-topbar-sub">{_esc(sello)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_estado_vacio() -> str | None:
    """
    Pantalla inicial: presentación breve y preguntas de ejemplo.

    Sustituye a la antigua pantalla de bienvenida con botón "Comenzar":
    aquella obligaba a un clic que no aportaba nada. Aquí el propio estado
    vacío del chat hace de portada y las sugerencias arrancan la conversación.

    Retorna
    -------
    str | None
        Texto de la sugerencia pulsada, o None si no se ha pulsado ninguna.
    """
    st.markdown(
        """
        <div class="jn-empty">
          <div class="jn-empty-kicker">Asistente turístico</div>
          <h1>Jaén, contada<br>por quien la <em>conoce</em>.</h1>
          <p>
            Pregúntame por la historia de un monumento, pídeme dónde comer cerca
            de donde estés o deja que te organice el viaje día a día. Respondo
            con una base documental de la ciudad, no de memoria.
          </p>
          <div class="jn-empty-label">Para empezar</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Las sugerencias se envuelven en un contenedor con el mismo ancho y
    # centrado que el bloque de texto, para que compartan el eje izquierdo.
    elegida: str | None = None

    with st.container(key="jn-sug-wrap"):
        izquierda, derecha = st.columns(2, gap="small")
        for i, sugerencia in enumerate(SUGERENCIAS):
            columna = izquierda if i % 2 == 0 else derecha
            with columna:
                if st.button(sugerencia, key=f"jn-sug-{i}", use_container_width=True):
                    elegida = sugerencia

    return elegida


# ---------------------------------------------------------------------------
# Mensajes
# ---------------------------------------------------------------------------

def render_mensaje_usuario(texto: str, indice: int | str) -> None:
    """Dibuja un mensaje del usuario alineado a la derecha."""
    with st.container(key=f"jn-user-{indice}"):
        st.markdown(
            f'<div class="jn-said">{_esc(texto)}</div>',
            unsafe_allow_html=True,
        )


def _nombres_de_fuentes(fuentes: list[str]) -> list[str]:
    """
    Devuelve los nombres de las entidades que fundamentan una respuesta.

    Todos los chunks se indexaron con la misma cabecera ("Restaurante: Grazie
    Mille."), así que el nombre se saca de ahí. Se conserva el orden de
    recuperación y se descartan los repetidos: una misma entidad puede aportar
    varios fragmentos y citarla dos veces no dice nada.

    Parámetros
    ----------
    fuentes : list[str]  Textos de los chunks recuperados.

    Retorna
    -------
    list[str]  Nombres únicos, en el orden en que se recuperaron.
    """
    nombres: list[str] = []
    for fragmento in fuentes:
        nombre = extraer_nombre_entidad(fragmento)
        if not nombre:
            continue
        # No basta con comparar el nombre exacto: la misma entidad está
        # titulada de varias formas en las fuentes scrapeadas, y los Baños
        # Árabes se citaban tres veces seguidas con tres nombres distintos.
        if any(mismo_sitio(nombre, ya) for ya in nombres):
            continue
        nombres.append(nombre)
    return nombres


def _render_fuentes(fuentes: list[str], indice: int | str) -> None:
    """
    Cita las entidades en las que se apoya la respuesta.

    Es el gesto de transparencia del sistema: deja ver que lo que dice el
    asistente sale de la base documental y no del modelo.

    Se citan por NOMBRE y no con un enlace porque es la atribución que los
    datos soportan de verdad. Los 66 restaurantes y los 19 hoteles traen su
    URL de TripAdvisor en el JSON de origen, pero los 'lugares' —que son el
    grueso del contenido cultural— no tienen enlace por entidad, y una
    interfaz que unas veces enlaza y otras no se lee peor que una que cita
    siempre igual. (Las URL, además, se perdieron al construir los chunks: no
    hay ni una en la colección.)

    El volcado de los fragmentos en bruto queda detrás del interruptor de la
    barra lateral: entre la conversación desentonaba, pero hay que poder
    enseñarlo al defender el trabajo.
    """
    if not fuentes:
        return

    nombres = _nombres_de_fuentes(fuentes)
    if nombres:
        etiquetas = "".join(
            f'<span class="jn-fuente">{_esc(nombre)}</span>' for nombre in nombres
        )
        st.markdown(
            f'<div class="jn-fuentes"><span class="jn-fuentes-k">Fuentes</span>'
            f"{etiquetas}</div>",
            unsafe_allow_html=True,
        )

    if not st.session_state.get("jn-ver-fragmentos"):
        return

    total = len(fuentes)
    etiqueta = (
        "Ver el fragmento consultado"
        if total == 1
        else f"Ver los {total} fragmentos consultados"
    )

    with st.expander(etiqueta, expanded=False):
        bloques = [
            f'<div class="jn-source"><span class="jn-source-n">{i}</span>'
            f"{_esc(_resumir(fragmento))}</div>"
            for i, fragmento in enumerate(fuentes, start=1)
        ]
        st.markdown("".join(bloques), unsafe_allow_html=True)


def render_mensaje_asistente(mensaje: dict, indice: int | str) -> None:
    """
    Dibuja una respuesta del asistente: texto, metadatos y fuentes.

    Parámetros
    ----------
    mensaje : dict
        Claves usadas: 'content', 'intencion', 'timestamp', 'latencia', 'fuentes'.
    indice : int | str
        Identificador para la clave del contenedor (ancla del CSS).
    """
    with st.container(key=f"jn-bot-{indice}"):
        st.markdown(mensaje.get("content", ""))

        fuentes = mensaje.get("fuentes") or []

        # Las fuentes van pegadas a la respuesta, antes que los metadatos: son
        # parte de lo que se le cuenta al turista, no instrumentación.
        _render_fuentes(fuentes, indice)

        # -- Pie de metadatos ------------------------------------------------
        piezas: list[str] = []

        intencion = mensaje.get("intencion", "")
        if intencion in _INTENCION:
            clase, etiqueta = _INTENCION[intencion]
            piezas.append(f'<span class="jn-chip {clase}">{etiqueta}</span>')

        if fuentes:
            piezas.append(
                f"{len(fuentes)} fragmento{'s' if len(fuentes) != 1 else ''}"
            )

        latencia = mensaje.get("latencia")
        if latencia:
            piezas.append(f"{latencia:.1f} s")

        marca = mensaje.get("timestamp", "")
        if marca:
            piezas.append(marca)

        if piezas:
            separador = '<span class="jn-meta-dot">·</span>'
            st.markdown(
                f'<div class="jn-meta">{separador.join(piezas)}</div>',
                unsafe_allow_html=True,
            )


def render_historial(mensajes: list[dict]) -> None:
    """Recorre el historial de la sesión y dibuja cada mensaje."""
    for i, mensaje in enumerate(mensajes):
        if mensaje.get("role") == "user":
            render_mensaje_usuario(mensaje.get("content", ""), i)
        else:
            render_mensaje_asistente(mensaje, i)


# ---------------------------------------------------------------------------
# Indicador de trabajo en curso
# ---------------------------------------------------------------------------

def html_trabajando(nodo: str | None = None) -> str:
    """
    Devuelve el HTML del indicador de progreso para un nodo del grafo.

    Se actualiza conforme LangGraph va emitiendo los nodos que ejecuta, de modo
    que la espera cuenta lo que está pasando por dentro en vez de mostrar un
    "cargando" opaco.

    Parámetros
    ----------
    nodo : str | None
        Nombre del nodo en ejecución ('router', 'geo', ...). None para el
        estado inicial, antes de que el grafo emita nada.
    """
    paso, matiz = _PASOS_NODO.get(nodo or "", _PASO_INICIAL)
    return (
        '<div class="jn-working">'
        '<span class="jn-pulse"><i></i><i></i><i></i></span>'
        '<span class="jn-working-label">'
        f'<span class="jn-working-step">{_esc(paso)}</span>'
        f'<span class="jn-working-hint">{_esc(matiz)}</span>'
        "</span></div>"
    )
