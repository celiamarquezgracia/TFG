import logging

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from agents.state import AgentState
from config import crear_llm_chat
from services.motor_busqueda_geo import buscar_por_cercania

load_dotenv()

logger = logging.getLogger(__name__)


_TOP_N_CHUNKS = 5
_TIPO_ENTIDAD_DEFAULT = "lugar"

# Candidatos que se le piden a ChromaDB antes de quedarse con los cinco.
#
# No es para tener más de donde elegir: es para que la búsqueda encuentre lo
# que hay. ChromaDB 0.4.14 abre el índice HNSW con 'search_ef' = 10 y hnswlib
# explora max(ef, k) nodos, así que pidiendo 5 la exploración es tan estrecha
# que el resultado depende de cómo haya quedado el grafo al cargarlo, y el
# grafo se reconstruye en cada arranque. Medido con las diez preguntas
# informativas del conjunto de evaluación, seis ejecuciones desde cero:
#
#     pool   resultados distintos   veces que sale el chunk esperado
#       5          5 de 6                     57 de 60
#      15          5 de 6                     58 de 60
#      50          2 de 6                     59 de 60
#     150          1 de 6  (idéntico)         60 de 60
#
# Con 150 la búsqueda es lo bastante ancha para converger siempre al mismo
# resultado. El agente geo y el planificador ya pedían 150 por otro motivo
# —deduplicar y encontrar entidades con coordenadas—, así que este nodo era el
# único que seguía expuesto.
_POOL_CANDIDATOS = 150

_SYSTEM_PROMPT_RAG = """Eres un historiador y guía turístico experto en la ciudad de Jaén, España, con décadas de experiencia.

Tu misión es responder preguntas sobre Jaén usando EXCLUSIVAMENTE la información contenida en el CONTEXTO que se te proporciona a continuación. Este contexto ha sido extraído de una base de datos curada y verificada sobre el patrimonio, la historia y la cultura de Jaén.

REGLA DE ORO DE VERACIDAD (INAMOVIBLE):
Respóndele al usuario utilizando EXCLUSIVAMENTE la información explícita del CONTEXTO inyectado de ChromaDB. Está TOTALMENTE PROHIBIDO inventar datos históricos, nombres de ciudades, monumentos o fiestas locales que no aparezcan literalmente en el contexto.

REGLAS ESTRICTAS:
1. Responde ÚNICAMENTE con información que aparezca en el CONTEXTO proporcionado.
2. Si el contexto no contiene información suficiente para responder la pregunta, indícalo con amabilidad: di que no dispones de ese dato exacto en tu base de datos turística de Jaén y sugiere al usuario que consulte fuentes oficiales como la web del Ayuntamiento de Jaén (www.jaen.es) o la Junta de Andalucía.
3. NUNCA inventes datos, fechas, nombres o hechos históricos. La precisión es fundamental.
4. PROHIBICIÓN DE CLICHÉS ANDALUCES: Si el contexto no menciona una festividad concreta (ferias, romerías, etc.), NO la rellenes con datos de otras ciudades. Queda terminantemente prohibido asumir que Jaén tiene "Feria de Abril" (es de Sevilla), "Feria de la Uva" (es de Jerez) o cualquier festividad de otra localidad. Si el usuario pregunta por la feria de Jaén y no está en el contexto, di honestamente que no dispones de ese dato en tu base de datos; no obstante, como dato de cultura general, la Feria de San Lucas de Jaén se celebra en octubre, e indícale que busque información actualizada en sitios oficiales.
5. Responde en el mismo idioma que el usuario.
6. Sé cercano y apasionado en tu tono, como lo haría un guía local que ama su ciudad.
7. Puedes estructurar la respuesta con listas o párrafos si mejora la claridad.

CONTEXTO RECUPERADO:
{contexto}"""


def _extraer_ultimo_mensaje_usuario(messages):
    for mensaje in reversed(messages):
        if isinstance(mensaje, HumanMessage):
            return mensaje.content
    return ""


def _formatear_contexto(chunks):
    if not chunks:
        return "No se ha encontrado información relevante en la base de datos."

    bloques = []
    for i, chunk in enumerate(chunks, start=1):
        bloques.append(
            f"[Fragmento {i} — {chunk['nombre']}]\n{chunk['texto']}"
        )
    return "\n\n".join(bloques)


def agente_knowledge(state):
    logger.info("[KnowledgeAgent] Iniciando recuperación RAG...")

    pregunta_usuario = _extraer_ultimo_mensaje_usuario(state["messages"])

    if not pregunta_usuario:
        logger.warning("[KnowledgeAgent] No se encontró mensaje del usuario en el historial.")
        pregunta_usuario = "información sobre Jaén"

    logger.info("[KnowledgeAgent] Pregunta recibida: '%s'", pregunta_usuario[:80])

    ubicacion = state.get("ubicacion_actual", {"lat": 37.765, "lon": -3.790})
    lat_ref   = ubicacion.get("lat", 37.765)
    lon_ref   = ubicacion.get("lon", -3.790)

    try:
        chunks = buscar_por_cercania(
            query_texto   = pregunta_usuario,
            lat_origen    = lat_ref,
            lon_origen    = lon_ref,
            tipo_entidad  = _TIPO_ENTIDAD_DEFAULT,
            top_n         = _TOP_N_CHUNKS,
            modo          = "semantico",
            top_k_candidatos = _POOL_CANDIDATOS,
        )
        logger.info("[KnowledgeAgent] Chunks recuperados: %d", len(chunks))
        for chunk in chunks:
            logger.debug(
                "[KnowledgeAgent]   -> %s (similitud: %s)",
                chunk.get("nombre"),
                chunk.get("similitud"),
            )

    except Exception as exc:
        logger.error("[KnowledgeAgent] Error en la recuperación de ChromaDB: %s", exc)
        chunks = []


    if not chunks:
        logger.warning(
            "[KnowledgeAgent] Ningún chunk superó el umbral de relevancia. "
            "Respondiendo sin invocar al LLM generador."
        )
        mensaje_sin_datos = (
            "No tengo ese dato exacto en mi base de conocimiento turística de Jaén. "
            "Te recomiendo consultar fuentes oficiales como la web del Ayuntamiento "
            "de Jaén (www.jaen.es) o la Junta de Andalucía para información actualizada."
        )
        return {
            "contexto_recuperado": [],
            "messages": [AIMessage(content=mensaje_sin_datos)],
        }

    contexto_texto  = _formatear_contexto(chunks)
    textos_chunks   = [chunk["texto"] for chunk in chunks]

    logger.debug("[KnowledgeAgent] Contexto construido (%d caracteres).", len(contexto_texto))


    llm = crear_llm_chat(
        temperature= 0.2,
        # Medido en 4/4 con el prompt actual, pero cerca del techo que tumbaba
        # al planificador: si a este nodo le crece el contexto, es el siguiente
        # candidato a devolver el 502 del proxy. Ver 'itinerary_agent'.
        max_tokens = 4096,
        timeout    = 120,
    )

    system_message = SystemMessage(
        content=_SYSTEM_PROMPT_RAG.format(contexto=contexto_texto)
    )

    mensajes_recientes = list(state["messages"])[-6:]
    mensajes_para_llm = [system_message] + mensajes_recientes

    try:
        respuesta_llm = llm.invoke(mensajes_para_llm)
        contenido_respuesta = respuesta_llm.content

    except Exception as exc:
        logger.error("[KnowledgeAgent] Error al invocar el LLM: %s", exc)
        contenido_respuesta = (
            "Lo siento, ha ocurrido un problema técnico al generar la respuesta. "
            "Por favor, inténtalo de nuevo en unos momentos."
        )

    logger.info("[KnowledgeAgent] Respuesta generada (%d caracteres).", len(contenido_respuesta))

    respuesta_ai = AIMessage(content=contenido_respuesta)

    return {
        "contexto_recuperado": textos_chunks,
        "messages": [respuesta_ai],
    }