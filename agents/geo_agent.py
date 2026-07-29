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
    "donde dormir", "donde quedarme",
})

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

CONTEXTO DE SITIOS CERCANOS:
{contexto}"""


# ---------------------------------------------------------------------------
# Funciones auxiliares
# ---------------------------------------------------------------------------

def _detectar_tipo_entidad(texto: str) -> tuple[str, str]:
    """
    Analiza el mensaje del usuario e infiere el tipo de entidad buscada.

    Compara el texto (en minúsculas) contra los conjuntos de palabras clave
    definidos para restaurantes y hoteles. Si no hay coincidencia, asume
    que el turista busca lugares de interés turístico.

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
    texto_lower = texto.lower()

    # Tokenizar para comparar palabras completas y evitar falsos positivos
    tokens = set(re.findall(r"\b\w+\b", texto_lower))

    if tokens & _PALABRAS_RESTAURANTE:
        return "restaurante", "restaurantes"

    if tokens & _PALABRAS_HOTEL:
        return "hotel", "hoteles"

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


def _formatear_contexto_geo(chunks: list[dict]) -> str:
    """
    Convierte la lista de chunks en un bloque de texto para el prompt del LLM.

    Incluye la distancia real de cada resultado para que el modelo pueda
    citarla en su respuesta como referencia espacial concreta.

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
    for i, chunk in enumerate(chunks, start=1):
        distancia_km  = chunk.get("distancia_km", 0.0)

        # Representar la distancia de forma legible
        if distancia_km < 1.0:
            distancia_str = f"{int(round(distancia_km * 1000))} metros"
        else:
            distancia_str = f"{round(distancia_km, 1)} km"

        bloques.append(
            f"[Opción {i} — {chunk['nombre']} | {distancia_str} desde tu ubicación]\n"
            f"{chunk['texto']}"
        )

    return "\n\n".join(bloques)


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