"""
agents/geo_agent.py
====================
Nodo 3 del grafo LangGraph: Agente de Geo-Recomendaciones (Ruta B).

Este nodo se activa cuando el router detecta la intención
'recomendacion_geo': el turista quiere encontrar sitios (monumentos,
restaurantes u hoteles) cerca de su ubicación actual.

A diferencia del agente de conocimiento (RAG cultural), este nodo
pone el énfasis en la PROXIMIDAD FÍSICA: los resultados se ordenan
por distancia real desde las coordenadas del turista y el LLM actúa
como un conserje GPS que justifica cada recomendación con la distancia.

Flujo interno:
--------------
  1. CLASIFICACIÓN DEL TIPO  : detecta si el usuario busca un lugar,
                               un restaurante o un hotel analizando
                               las palabras clave del mensaje.

  2. RECUPERACIÓN GEO        : llama a 'buscar_por_cercania' con las
                               coordenadas actuales del turista y el
                               tipo de entidad detectado.

  3. GENERACIÓN GPS          : el LLM usa las distancias reales (en km)
                               para redactar recomendaciones cercanas y
                               con referencias espaciales concretas.

Dependencias:
-------------
  - langchain-openai  >= 1.1.0
  - langchain-core    >= 1.2.0
  - python-dotenv     >= 0.21.0
  - services.motor_busqueda_geo  (módulo propio del proyecto)
"""

import logging
import os
import re
import unicodedata

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from agents.state import AgentState
from services.motor_busqueda_geo import buscar_por_cercania

load_dotenv()

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuración
# ---------------------------------------------------------------------------

_MODEL_CHAT: str = "15 - Apertus-8B-Instruct-2509 - A new swiss model from September 2025"

# Número de sitios cercanos a recuperar y presentar al turista.
_TOP_N_RESULTADOS: int = 5

# Longitud máxima del detalle de cada sitio en el contexto del LLM. Sin tope,
# fichas como la del Parador encadenan más de treinta servicios y engordan el
# prompt sin mejorar la recomendación.
_MAX_DETALLE: int = 320

# Etiquetas de campo con las que se indexaron los chunks, y la forma en prosa
# con la que se sustituyen. Prohibirlas en el prompt NO funciona: el modelo las
# copia igualmente (se probó, y seguía escribiendo "Puntuación: 3,0.
# Categoria: 3 estrellas."). Se eliminan del contexto para que, aunque el
# modelo copie, lo que copie ya se lea como una frase.
_ETIQUETAS_A_PROSA: tuple[tuple[str, str], ...] = (
    (r"Puntuaci[oó]n\s*:\s*",           "valoración de "),
    (r"Categor[ií]a\s*:\s*",            "categoría de "),
    # "habitaciones con Habitaciones insonorizadas..." quedaba redundante,
    # porque los valores del campo ya empiezan por "Habitaciones".
    (r"Detalles de habitaci[oó]n\s*:\s*", "cuenta con "),
    (r"Tipos disponibles\s*:\s*",       "dispone de "),
    (r"Tipos de cocina\s*,?\s*",        "cocina "),
    (r"Tipos de comidas\s*,?\s*",       "sirve "),
    (r"Servicios\s*:\s*",               "ofrece "),
    (r"Caracter[ií]sticas\s*:\s*",      ""),
    (r"Descripci[oó]n\s*:\s*",          ""),
    (r"VENTAJAS\s*,?\s*",               ""),
    (r"Idiomas\s*:\s*",                 "idiomas: "),
)

# ---------------------------------------------------------------------------
# Mapa de palabras clave → tipo de entidad en ChromaDB
# ---------------------------------------------------------------------------
# Cada entrada relaciona un conjunto de palabras que el turista podría usar
# con el valor 'tipo' exacto almacenado como metadato en la colección.

_PALABRAS_RESTAURANTE: frozenset[str] = frozenset({
    "comer", "restaurante", "tapas", "cenar", "cena", "almorzar",
    "almuerzo", "bar", "cafetería", "cafeteria", "comida", "gastronomía",
    "gastronomia", "comer algo", "donde comer", "donde cenar",
})

_PALABRAS_HOTEL: frozenset[str] = frozenset({
    "dormir", "hotel", "hostal", "alojamiento", "hospedaje", "pensión",
    "pension", "habitación", "habitacion", "cama", "pernoctar",
    "apartamento", "albergue", "quedarme", "quedarnos",
    "donde dormir", "donde quedarme", "donde alojarme",
})


# Los conjuntos de arriba se preparan una sola vez separando las claves de una
# palabra (que se comparan contra los tokens del mensaje) de las de varias (que
# se buscan como subcadena). Todo sin acentos, para que "pensión" y "pension"
# o "dónde comer" y "donde comer" se traten igual.

def _sin_acentos(texto: str) -> str:
    """Devuelve el texto en minúsculas y sin tildes ni diacríticos."""
    return "".join(
        c for c in unicodedata.normalize("NFD", texto.lower())
        if unicodedata.category(c) != "Mn"
    )


def _separar_claves(palabras: frozenset[str]) -> tuple[frozenset[str], tuple[str, ...]]:
    """Divide un conjunto de claves en las de una palabra y las de varias."""
    normalizadas = {_sin_acentos(p) for p in palabras}
    return (
        frozenset(p for p in normalizadas if " " not in p),
        tuple(p for p in normalizadas if " " in p),
    )


_UNA_RESTAURANTE, _VARIAS_RESTAURANTE = _separar_claves(_PALABRAS_RESTAURANTE)
_UNA_HOTEL,       _VARIAS_HOTEL       = _separar_claves(_PALABRAS_HOTEL)

# ---------------------------------------------------------------------------
# NOTA sobre el filtro de precio
# ---------------------------------------------------------------------------
# El campo 'rango_precio' está embebido en el TEXTO del chunk
# (ej: "Rango de precio: económico"), NO como metadato de ChromaDB.
# ChromaDB solo puede filtrar por metadatos indexados. Por tanto,
# el filtro where={"rango_precio": "bajo"} siempre devuelve 0 resultados.
#
# La estrategia correcta es dejar que la búsqueda semántica encuentre
# los restaurantes relevantes (el embedding del texto incluye el precio)
# y mencionar la preferencia de precio en el prompt del sistema para que
# el LLM la tenga en cuenta al redactar la respuesta.
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Prompt del sistema para el agente GPS
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT_GEO = """Eres un conserje de hotel local y guía experto en la ciudad de Jaén, España.

Tu misión es presentar las siguientes recomendaciones de {tipo_etiqueta} al turista de forma cercana, natural y profesional.

REGLAS OBLIGATORIAS:
1. TRANSPARENCIA ESPACIAL (CRÍTICO): Si en el historial de chat el usuario NO ha especificado coordenadas ni un monumento de referencia, aclara en tu primera frase que, al no conocer su ubicación exacta, estás tomando como punto de partida el centro histórico (entorno de la Catedral / Plaza de Santa María). Ejemplo: "Tomando como referencia el centro histórico de la ciudad, aquí tienes unas opciones fantásticas por la zona...".
2. GESTIÓN DE AMBIGÜEDAD (CRÍTICO): Si el usuario pide buscar en "otras zonas" o "sitios diferentes" pero NO especifica qué barrio o monumento quiere, NO te inventes distancias ni repitas los mismos locales en ubicaciones falsas. En su lugar, responde amablemente indicando que Jaén tiene zonas gastronómicas muy diversas y pídele que te especifique una (por ejemplo: el Bulevar/Expansión, la Avenida de Andalucía, o los alrededores del Castillo de Santa Catalina) para poder calcular las distancias correctamente.
3. Indica la distancia de cada sitio entre paréntesis al inicio del elemento de forma sutil. Evita frases repetitivas.
4. Usa EXCLUSIVAMENTE la información del CONTEXTO proporcionado. No inventes datos.
5. Responde en el mismo idioma que el usuario y mantén el orden del contexto.
6. PREFERENCIA DE PRECIO: Si el usuario mencionó una preferencia de precio (barato, económico, caro, etc.), tenla en cuenta para ordenar o destacar las opciones del contexto que más encajen. No inventes precios que no aparezcan en el contexto.
7. REDACCIÓN (CRÍTICO): El CONTEXTO es material en bruto, no un texto para copiar. Escribe con tus palabras, en frases completas. Está PROHIBIDO reproducir las etiquetas de campo del contexto ("Características:", "Puntuación:", "Categoria:", "Detalles de habitación:", "Tipos disponibles:", "Servicios:") y también los guiones y la enumeración con la que se te presenta. Convierte esos datos en prosa: en vez de "Características: Tipos de cocina, Italiana, Pizza", escribe "cocina italiana y pizzería".

CONTEXTO DE SITIOS CERCANOS:
{contexto}"""


# ---------------------------------------------------------------------------
# Funciones auxiliares
# ---------------------------------------------------------------------------

def _detectar_tipo_entidad(texto: str) -> tuple[str, str]:
    """
    Analiza el mensaje del usuario e infiere el tipo de entidad buscada.

    Acertar aquí es CRÍTICO: si el tipo se detecta mal, la búsqueda se hace
    sobre la colección equivocada y el LLM recibe un contexto que no responde
    a la pregunta. Ante "¿Qué hoteles hay en Jaén?" se recuperaban monumentos
    y el modelo, sin un solo hotel delante, se los inventaba.

    Por eso la comparación contempla tres cosas que antes no:
      - El PLURAL. Las claves están en singular y la comparación era por token
        exacto, así que "hotel" acertaba pero "hoteles" no; lo mismo con
        "restaurantes", "bares" o "alojamientos". Se prueban también las
        formas sin la terminación de plural.
      - Las claves de VARIAS PALABRAS ("donde comer", "donde dormir"), que al
        comparar token a token no podían casar nunca y eran entradas muertas.
      - Los ACENTOS, para que "pensión" y "pension" se traten igual.

    Parámetros
    ----------
    texto : str
        Texto del último mensaje del usuario.

    Retorna
    -------
    tuple[str, str]
        - tipo_entidad : valor exacto del metadato en ChromaDB
                         ("lugar", "restaurante" o "hotel").
        - tipo_etiqueta: etiqueta legible para el prompt del LLM
                         ("lugares de interés", "restaurantes" u "hoteles").
    """
    texto_normalizado = _sin_acentos(texto)
    tokens = set(re.findall(r"\b\w+\b", texto_normalizado))

    # Cada token aporta también su forma sin plural, así que basta con
    # mantener las claves en singular.
    formas: set[str] = set()
    for token in tokens:
        formas.add(token)
        if len(token) > 4 and token.endswith("es"):
            formas.add(token[:-2])      # hoteles -> hotel, bares -> bar
        if len(token) > 3 and token.endswith("s"):
            formas.add(token[:-1])      # restaurantes -> restaurante

    for una_palabra, varias_palabras, tipo, etiqueta in (
        (_UNA_RESTAURANTE, _VARIAS_RESTAURANTE, "restaurante", "restaurantes"),
        (_UNA_HOTEL,       _VARIAS_HOTEL,       "hotel",       "hoteles"),
    ):
        if formas & una_palabra:
            return tipo, etiqueta
        if any(clave in texto_normalizado for clave in varias_palabras):
            return tipo, etiqueta

    return "lugar", "lugares de interés"


def _extraer_ultimo_mensaje_usuario(messages: list) -> str:
    """
    Devuelve el texto del último HumanMessage del historial.

    Parámetros
    ----------
    messages : list[BaseMessage]
        Historial de mensajes del estado del grafo.

    Retorna
    -------
    str  Contenido del último mensaje del usuario, o "" si no hay ninguno.
    """
    for mensaje in reversed(messages):
        if isinstance(mensaje, HumanMessage):
            return mensaje.content
    return ""


def _limpiar_texto_chunk(texto: str, nombre: str) -> str:
    """
    Convierte el texto crudo de un chunk en prosa presentable.

    Los chunks se indexaron con una forma pensada para el buscador, no para
    leerse: empiezan por "Hotel: <nombre>." y traen listas de Python literales
    ("Detalles de habitación: ['Aire acondicionado', 'Caja fuerte']"), a veces
    vacías. Apertus-8B no las reformula: las copia tal cual a la respuesta, y
    el turista acaba leyendo corchetes y comillas.

    En vez de pedirle al modelo que no copie —cosa que no cumple—, se le
    entrega el contexto ya legible, de modo que copiarlo deje de ser un
    problema.

    Parámetros
    ----------
    texto  : str  Texto del chunk tal como está en ChromaDB.
    nombre : str  Nombre de la entidad, que suele venir repetido al principio.

    Retorna
    -------
    str  Texto en prosa, sin corchetes, comillas ni campos vacíos.
    """
    limpio = " ".join((texto or "").split())

    # Cabecera "Hotel: Hotel Xauen." — el nombre ya se indica aparte.
    limpio = re.sub(
        r"^(Lugar|Restaurante|Hotel)\s*:\s*[^.]{0,80}\.\s*", "", limpio, flags=re.I
    )
    limpio = re.sub(r"^Descripci[oó]n\s*:\s*", "", limpio, flags=re.I)

    # Campos sin contenido: "Tipos disponibles: []", "Servicios: No especificado".
    limpio = re.sub(r"[^.:]{1,40}:\s*\[\s*\]\s*\.?", "", limpio)
    limpio = re.sub(r"[^.:]{1,40}:\s*(N/A|No especificado)\s*\.?", "", limpio, flags=re.I)

    # Listas de Python -> enumeración normal.
    def _lista_a_prosa(coincidencia: re.Match) -> str:
        elementos = [
            e.strip(" '\"")
            for e in coincidencia.group(1).split("',")
        ]
        elementos = [e for e in elementos if e]
        return ", ".join(elementos)

    limpio = re.sub(r"\[([^\[\]]*)\]", _lista_a_prosa, limpio)

    # Etiquetas de campo -> prosa.
    for patron, sustituto in _ETIQUETAS_A_PROSA:
        limpio = re.sub(patron, sustituto, limpio)

    # El nombre solo se quita si ENCABEZA el texto. Quitarlo en mitad de una
    # frase dejaba oraciones rotas ("Bienvenido a, una fantástica opción").
    if nombre:
        limpio = re.sub(rf"^{re.escape(nombre)}\s*[.:,]?\s*", "", limpio)

    limpio = re.sub(r"\s+([.,;])", r"\1", limpio)
    limpio = re.sub(r"\.\s*\.", ".", limpio)
    limpio = " ".join(limpio.split()).strip(" .,;")

    if not limpio:
        return "Sin detalles adicionales."

    # Recorte: algunos chunks encadenan decenas de servicios y disparan el
    # tamaño del prompt sin aportar nada a una recomendación de cinco sitios.
    if len(limpio) > _MAX_DETALLE:
        corte = limpio[:_MAX_DETALLE]
        ultimo_punto = corte.rfind(". ")
        limpio = (
            corte[:ultimo_punto + 1] if ultimo_punto > _MAX_DETALLE // 2
            else corte.rsplit(" ", 1)[0] + "…"
        )

    return limpio


def _formatear_contexto_geo(chunks: list[dict]) -> str:
    """
    Convierte la lista de chunks en un bloque de texto para el prompt del LLM.

    Cada sitio se presenta como una línea de lista corriente con su distancia
    real, para que el modelo pueda citarla como referencia espacial.

    Se evitan a propósito los marcadores del tipo "[Opción 1 — ... | ...]" que
    se usaban antes: el modelo los reproducía literalmente en la respuesta al
    turista, corchetes incluidos.

    Parámetros
    ----------
    chunks : list[dict]
        Resultados de 'buscar_por_cercania', con claves:
        'nombre', 'distancia_km' y 'texto'.

    Retorna
    -------
    str  Texto del contexto enriquecido con distancias.
    """
    if not chunks:
        return "No se han encontrado sitios de ese tipo en la zona."

    bloques: list[str] = []
    for chunk in chunks:
        distancia_km = chunk.get("distancia_km", 0.0)

        # Representar la distancia de forma legible
        if distancia_km < 1.0:
            distancia_str = f"a {int(round(distancia_km * 1000))} metros"
        else:
            distancia_str = f"a {round(distancia_km, 1)} km"

        nombre = chunk["nombre"]
        detalle = _limpiar_texto_chunk(chunk.get("texto", ""), nombre)

        bloques.append(f"- {nombre} ({distancia_str}): {detalle}")

    return "\n".join(bloques)


# ---------------------------------------------------------------------------
# Nodo principal del grafo
# ---------------------------------------------------------------------------

def agente_geo(state: AgentState) -> dict:
    """
    Nodo LangGraph: Agente de Geo-Recomendaciones.

    Detecta qué tipo de sitio busca el turista, recupera los más cercanos
    desde ChromaDB usando coordenadas reales del estado, y genera
    recomendaciones contextualizadas con referencias espaciales concretas.

    Parámetros
    ----------
    state : AgentState
        Estado compartido del grafo. Se leen:
          - 'messages'         : historial de conversación.
          - 'ubicacion_actual' : coordenadas GPS del turista.

    Retorna
    -------
    dict
        Campos del estado modificados:
          - 'contexto_recuperado' : list[str]   Textos de los chunks usados.
          - 'messages'            : list         Nuevo AIMessage de respuesta.
    """
    logger.info("[GeoAgent] Iniciando búsqueda geo-semántica...")

    # -- 1. Extraer el mensaje del usuario ----------------------------------
    mensaje_usuario = _extraer_ultimo_mensaje_usuario(state["messages"])

    if not mensaje_usuario:
        logger.warning("[GeoAgent] Historial sin mensajes del usuario.")
        mensaje_usuario = "sitios que visitar en Jaén"

    # -- 2. Detectar el tipo de entidad que busca el turista ----------------
    tipo_entidad, tipo_etiqueta = _detectar_tipo_entidad(mensaje_usuario)
    logger.info(
        "[GeoAgent] Tipo detectado: '%s' (%s)", tipo_entidad, tipo_etiqueta
    )

    # -- 3. Obtener coordenadas actuales del turista del estado --------------
    ubicacion  = state.get("ubicacion_actual", {"lat": 37.765, "lon": -3.790})
    lat_turista = ubicacion.get("lat", 37.765)
    lon_turista = ubicacion.get("lon", -3.790)

    logger.info(
        "[GeoAgent] Coordenadas de referencia: lat=%.4f, lon=%.4f",
        lat_turista, lon_turista,
    )

    # -- 4. Recuperación geo-semántica desde ChromaDB -----------------------
    # NOTA: No se aplica filtro de metadatos por precio porque 'rango_precio'
    # está embebido en el texto del chunk, no indexado como metadato separado.
    # La búsqueda semántica ya tiene en cuenta el precio al comparar embeddings.
    try:
        chunks = buscar_por_cercania(
            query_texto      = mensaje_usuario,
            lat_origen       = lat_turista,
            lon_origen       = lon_turista,
            tipo_entidad     = tipo_entidad,
            top_n            = _TOP_N_RESULTADOS,
            modo             = "geografico",
            # En modo geográfico el filtro 'where={tipo}' de ChromaDB ya
            # garantiza que los resultados son del tipo correcto (restaurante,
            # hotel o lugar). El umbral semántico NO aplica aquí: para una
            # query corta como "un restaurante barato" la similitud coseno
            # con descripciones específicas puede ser legítimamente baja
            # (~0.2), y un umbral de 0.35 descartaría TODOS los candidatos.
            umbral_similitud = 0.0,
        )
        logger.info("[GeoAgent] Resultados recuperados: %d", len(chunks))

    except Exception as exc:
        logger.error("[GeoAgent] Error en búsqueda ChromaDB: %s", exc)
        chunks = []

    # -- Fallback honesto: si no hay ningún candidato relevante, no --------
    # -- invocamos al LLM con un contexto vacío (eso es lo que le da pie  --
    # -- a "inventarse" un restaurante que suena plausible).              --
    if not chunks:
        logger.warning(
            "[GeoAgent] Sin resultados relevantes. Respondiendo sin invocar al LLM."
        )
        mensaje_sin_datos = (
            f"No he encontrado {tipo_etiqueta} que encajen con tu petición en mi "
            "base de datos de Jaén. ¿Puedes darme más detalles (otra zona, otro "
            "tipo de precio o de cocina) para intentarlo de nuevo?"
        )
        return {
            "contexto_recuperado": [],
            "messages": [AIMessage(content=mensaje_sin_datos)],
        }

    # -- 5. Preparar contexto enriquecido con distancias reales -------------
    contexto_texto = _formatear_contexto_geo(chunks)
    textos_chunks  = [chunk["texto"] for chunk in chunks]

    # -- 6. Instanciar el LLM configurado como conserje GPS -----------------
    llm = ChatOpenAI(
        model      = _MODEL_CHAT,
        base_url   = os.getenv("URL_ALEMANIA"),
        api_key    = os.getenv("TOKEN"),
        temperature= 0.2,      # Respuestas reproducibles y fieles al contexto
        max_tokens = 1024,
        timeout    = 120,
    )

    # -- 7. Construir prompt del sistema con el contexto geolocalizado -------
    system_message = SystemMessage(
        content=_SYSTEM_PROMPT_GEO.format(
            tipo_etiqueta = tipo_etiqueta,
            contexto      = contexto_texto,
        )
    )

    # Solo los últimos 6 mensajes para no saturar el contexto
    mensajes_recientes = list(state["messages"])[-6:]
    mensajes_para_llm = [system_message] + mensajes_recientes

    # -- 8. Invocar el LLM y capturar la respuesta --------------------------
    try:
        respuesta_llm        = llm.invoke(mensajes_para_llm)
        contenido_respuesta  = respuesta_llm.content

    except Exception as exc:
        logger.error("[GeoAgent] Error al invocar el LLM: %s", exc)
        contenido_respuesta = (
            "Lo siento, ha ocurrido un problema técnico al generar las "
            "recomendaciones. Por favor, inténtalo de nuevo en un momento."
        )

    logger.info(
        "[GeoAgent] Respuesta generada (%d caracteres).", len(contenido_respuesta)
    )

    # -- 9. Devolver únicamente los campos modificados del estado -----------
    return {
        "contexto_recuperado": textos_chunks,
        "messages":            [AIMessage(content=contenido_respuesta)],
    }