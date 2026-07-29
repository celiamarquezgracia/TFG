import logging
import os

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from agents.state import AgentState
from services.motor_busqueda_geo import buscar_por_cercania

load_dotenv()

logger = logging.getLogger(__name__)


_MODEL_CHAT = "15 - Apertus-8B-Instruct-2509 - A new swiss model from September 2025"
_TOP_N_CHUNKS = 5
_TIPO_ENTIDAD_DEFAULT = "lugar"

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

    print(f"\n DEBUG [Knowledge] Pregunta extraída: '{pregunta_usuario}'")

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
            # Modo semántico: para preguntas culturales/históricas la
            # cercanía al punto de referencia NO es un criterio de
            # relevancia. Ordenar por distancia aquí (como se hacía antes)
            # podía descartar el chunk correcto en favor de uno simplemente
            # más cercano al centro histórico por defecto.
            modo          = "semantico",
        )
        logger.info("[KnowledgeAgent] Chunks recuperados: %d", len(chunks))

        print(f" DEBUG [Knowledge] Chunks devueltos por la función: {len(chunks)}")
        for c in chunks:
            print(f"   -> {c.get('nombre')} (similitud: {c.get('similitud')})")

    except Exception as exc:
        logger.error("[KnowledgeAgent] Error en la recuperación de ChromaDB: %s", exc)
        chunks = []

    # -- Fallback honesto: si nada supera el umbral de relevancia, no ------
    # -- llamamos al LLM generador con un contexto vacío/irrelevante.     --
    # -- Es preferible admitir que no tenemos el dato a dejar que el      --
    # -- modelo "rellene" el hueco con conocimiento propio (alucinación). --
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


    llm = ChatOpenAI(
        model      = _MODEL_CHAT,
        base_url   = os.getenv("URL_ALEMANIA"),
        api_key    = os.getenv("TOKEN"),
        temperature= 0.2,
        max_tokens = 4096,
        timeout    = 120,
    )

    system_message = SystemMessage(
        content=_SYSTEM_PROMPT_RAG.format(contexto=contexto_texto)
    )

    # Solo los últimos 6 mensajes para no saturar el contexto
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