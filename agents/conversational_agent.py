import logging
from typing import Literal

from dotenv import load_dotenv
from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
    trim_messages,
)
from pydantic import BaseModel, Field

from config import crear_llm_chat
from services.edicion_itinerario import menciona_rechazo


load_dotenv()

logger = logging.getLogger(__name__)


class ClasificacionIntencion(BaseModel):
    intencion: Literal[
        "conversacion",
        "pregunta_libre",
        "recomendacion_geo",
        "planificar_itinerario",
    ] = Field(
        description=(
            "Categoría de la intención del usuario. Debe ser exactamente uno de: "
            "'conversacion', 'pregunta_libre', 'recomendacion_geo', "
            "'planificar_itinerario'."
        )
    )

    razonamiento: str = Field(
        description=(
            "Breve explicación (1-2 frases) de por qué se ha elegido esa categoría."
        )
    )


_SYSTEM_PROMPT_ROUTER = (
    "Eres el agente coordinador de un asistente turístico inteligente especializado "
    "en la ciudad de Jaén, España.\n\n"
    "Tu única tarea es CLASIFICAR la intención del turista en exactamente una de "
    "estas 4 categorías:\n\n"
    "1. **conversacion**\n"
    "   Úsala cuando el usuario saluda, se despide, da las gracias, hace comentarios "
    "generales o charla sin pedir información concreta.\n"
    "   Ejemplos: \"Hola\", \"¿Cómo estás?\", \"Muchas gracias\", \"¡Hasta luego!\", "
    "\"Da igual\", \"No importa\".\n\n"
    "2. **pregunta_libre**\n"
    "   Úsala cuando el usuario hace una pregunta informativa o cultural sobre Jaén: "
    "historia, arte, arquitectura, tradiciones o explicaciones generales. "
    "NO implica pedir que le recomienden un establecimiento concreto.\n"
    "   Ejemplos: \"¿Cuándo se construyó la Catedral?\", "
    "\"¿Qué es el aceite de oliva virgen extra?\", \"Cuéntame sobre los Baños Árabes\", "
    "\"¿Cuál es la historia del castillo?\".\n\n"
    "3. **recomendacion_geo**\n"
    "   Úsala cuando el usuario pide que le RECOMIENDEN o SUGIERAN un restaurante, "
    "hotel, bar, lugar o sitio que visitar, independientemente de si menciona "
    "proximidad o no.\n"
    "   REGLA CLAVE: Si el usuario quiere que le digan CUÁL o DÓNDE ir "
    "(a comer, dormir, visitar), es SIEMPRE recomendacion_geo.\n"
    "   Ejemplos: \"Dime un restaurante en Jaén\", \"¿Qué restaurantes hay?\", "
    "\"Recomiéndame un sitio para comer\", \"¿Dónde puedo cenar?\", "
    "\"Un restaurante barato para familia\", \"¿Qué hay cerca de la Catedral?\", "
    "\"Recomiéndame un hotel\", \"¿Qué puedo visitar?\", "
    "\"Busca restaurantes económicos\", \"¿Dónde dormir en Jaén?\", "
    "\"Dime algún restaurante\", \"¿Qué monumentos puedo visitar?\".\n\n"
    "4. **planificar_itinerario**\n"
    "   Úsala cuando el usuario quiere organizar un viaje completo, con actividades "
    "para uno o varios días, horarios o una ruta estructurada.\n"
    "   Ejemplos: \"Quiero un plan para el fin de semana\", "
    "\"Organízame dos días en Jaén\", \"Hazme un itinerario para mañana\", "
    "\"Planifica mi visita\".\n\n"
    "REGLA DE DESAMBIGUACIÓN:\n"
    "- \"¿Qué monumentos tiene Jaén?\" → pregunta_libre (información general)\n"
    "- \"Recomiéndame un monumento que visitar\" → recomendacion_geo (pide sugerencia concreta)\n"
    "- \"Cuéntame sobre la gastronomía de Jaén\" → pregunta_libre (pregunta cultural)\n"
    "- \"Recomiéndame un restaurante\" / \"Dime un restaurante\" / \"¿Dónde comer?\" "
    "→ recomendacion_geo\n\n"
    "Analiza el historial de conversación completo para entender el contexto antes de clasificar.\n"
    "Responde ÚNICAMENTE con el JSON estructurado solicitado. No añadas texto adicional."
)

def _ultimo_mensaje_turista(messages) -> str:
    """Devuelve el texto del último mensaje escrito por el turista."""
    for mensaje in reversed(messages or []):
        if isinstance(mensaje, HumanMessage):
            return str(mensaje.content or "")
    return ""


def agente_conversacional(state):
    logger.info("[Router] Iniciando clasificación de intención...")

    # -- Atajo determinista: editar un itinerario que ya existe --------------
    # El modelo no puede distinguir "cámbialo por otro restaurante" de
    # "recomiéndame otro restaurante" leyendo solo el texto, porque son la
    # misma frase; lo que las separa es que haya un plan abierto, y eso el
    # router no lo miraba. Medido antes de este atajo: las tres formas de
    # pedir una sustitución acababan en el agente geo, que respondía con una
    # lista de sitios cercanos mientras el itinerario se quedaba igual.
    #
    # Se exige que exista un plan CON DÍAS y que el mensaje traiga una
    # expresión de rechazo, para no capturar peticiones normales.
    if (state.get("itinerario_actual") or {}).get("dias") and menciona_rechazo(
        _ultimo_mensaje_turista(state.get("messages"))
    ):
        logger.info(
            "[Router] Petición de cambio sobre el itinerario en curso. "
            "Se enruta al planificador sin consultar al modelo."
        )
        return {"intencion_detectada": "planificar_itinerario"}

    mensajes_recortados = trim_messages(
        state["messages"],
        max_tokens=6,
        strategy="last",
        token_counter=len,
        start_on="human",
        include_system=False,
    )

    # Un timeout corto y un reintento: la clasificación es una llamada mínima
    # (un JSON de dos campos), y si falla el turno entero se degrada a modo
    # conversacional, que tiene prohibido recomendar. Antes este cliente no
    # fijaba plazo, así que heredaba los 600 s del cliente de OpenAI y podía
    # dejar al turista esperando mucho más que cualquier otro nodo.
    llm = crear_llm_chat(
        temperature = 0,
        max_tokens  = 512,
        timeout     = 60,
        max_retries = 1,
    )

    router_chain = llm.with_structured_output(ClasificacionIntencion)

    mensajes_para_llm = [SystemMessage(content=_SYSTEM_PROMPT_ROUTER)] + mensajes_recortados

    try:
        clasificacion: ClasificacionIntencion = router_chain.invoke(mensajes_para_llm)
    except Exception as exc:
        logger.error("[Router] Error al clasificar intención: %s", exc)
        clasificacion = ClasificacionIntencion(
            intencion="conversacion",
            razonamiento="Error de clasificación. Se activa el modo conversacional por defecto.",
        )

    intencion = clasificacion.intencion

    if intencion == "conversacion":
        llm_respuesta = crear_llm_chat(
            temperature = 0.7,
            max_tokens  = 512,
            timeout     = 60,
        )

        system_conversacion = SystemMessage(
            content=(
                "Eres Jaén Assistant, un asistente turístico simpático, cercano y "
                                "experto en la ciudad de Jaén, España. Responde en el mismo idioma "
                                "que el usuario. Si te saludan, saluda y ofrece tu ayuda. "
                                "Si te agradecen o dicen frases de cierre o desinterés como 'da igual' o 'no importa', "
                                "responde con amabilidad y ponte a su disposición para cuando quieran planificar una ruta o preguntar algo cultural. "
                                "REGLA CRÍTICA: NUNCA recomiendes restaurantes, bares o monumentos en este modo conversacional, "
                                "ya que no dispones de la base de datos de geolocalización activa en este nodo. Limítate a ser amable y charlar."
            )
        )

        # La llamada va protegida: si el servidor de modelos está caído, la
        # clasificación de arriba ya habrá fallado y habrá caído aquí por
        # defecto, así que esta segunda llamada falla también. Sin capturarla,
        # la excepción sube y tumba el turno entero del grafo, y el turista ve
        # un error genérico incluso cuando lo que pedía era un itinerario.
        try:
            respuesta_llm = llm_respuesta.invoke(
                [system_conversacion] + mensajes_recortados
            )
            contenido = respuesta_llm.content
        except Exception as exc:
            logger.error("[Router] Error al generar la respuesta conversacional: %s", exc)
            contenido = (
                "Ahora mismo no puedo conectar con el servidor de modelos. "
                "Vuelve a intentarlo en unos segundos, por favor."
            )

        respuesta_ai = AIMessage(content=contenido)

        return {
            "intencion_detectada": intencion,
            "messages": [respuesta_ai],
        }

    return {
        "intencion_detectada": intencion,
    }