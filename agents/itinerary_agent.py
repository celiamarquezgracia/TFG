"""
agents/itinerary_agent.py
==========================
Nodo 4 del grafo LangGraph: Agente Planificador de Itinerarios (Ruta C).

Este nodo se activa cuando el router detecta la intención
'planificar_itinerario': el turista quiere construir un plan de viaje
estructurado con actividades organizadas por días y horarios.

Características principales:
------------------------------
  - PLANIFICACIÓN RAG     : recupera información de ChromaDB sobre lugares,
    restaurantes y hoteles de Jaén para que el plan se base en datos reales
    y no en conocimiento genérico del modelo.

  - CONTEXTO PROPORCIONAL : el número de entidades ofrecidas al LLM escala con
    los días que pide el turista. Un contexto fijo y pequeño era la causa de
    que el modelo repitiera sitios o se los inventara: con 4 lugares no se
    puede construir un plan de 3 días sin alucinar.

  - MODO INCREMENTAL      : si ya existe un itinerario en el estado, el
    agente actúa en modo edición (añade, modifica o elimina actividades
    según los comentarios del turista) en lugar de empezar desde cero.

  - SALIDA JSON           : se pide el plan como JSON en texto plano y se
    valida con Pydantic. 'with_structured_output' queda solo como repliegue
    porque Apertus-8B agota los max_tokens con este esquema (ver §7 del nodo).

Lo que este nodo NO hace:
-------------------------
Las restricciones de composición (número de comidas, franjas horarias, hotel
al final, paradas repetidas) y el cálculo de distancias entre paradas los
impone 'agents/validator_agent.py', que se ejecuta justo después. El modelo
las ignora de forma sistemática, así que se resuelven con reglas exactas
sobre la salida ya generada.

Dependencias:
-------------
  - langchain-openai  >= 1.1.0
  - langchain-core    >= 1.2.0
  - pydantic          >= 2.0
  - chromadb          == 0.4.14  (versión fijada del proyecto)
  - python-dotenv     >= 0.21.0
  - services.motor_busqueda_geo (módulo propio)
"""

import json
import logging
import os
import re
from typing import Literal

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from agents.state import AgentState
from services.motor_busqueda_geo import buscar_por_cercania

load_dotenv()

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuración
# ---------------------------------------------------------------------------

_MODEL_CHAT: str = "15 - Apertus-8B-Instruct-2509 - A new swiss model from September 2025"

# Entidades a ofrecer al LLM POR DÍA de itinerario. El planificador necesita
# suficiente variedad para no repetir sitios ni inventárselos: con 4 lugares en
# el contexto era imposible construir un plan de 3 días (18 actividades) sin
# alucinar. Los valores se multiplican por el número de días detectado.
_LUGARES_POR_DIA:     int = 5
_RESTAURANTES_POR_DIA: int = 3

# Topes absolutos, para no saturar la ventana de contexto en planes muy largos.
_MAX_LUGARES:      int = 18
_MAX_RESTAURANTES: int = 10
_MAX_HOTELES:      int = 4

# Pool de chunks que se pide a ChromaDB antes de deduplicar por entidad.
# Es el parámetro crítico: la base guarda varios chunks por entidad, así que un
# pool pequeño colapsa a muy pocas entidades únicas y, sobre todo, a muy pocas
# CON coordenadas (las que no las tienen reciben 999 km y el orden geográfico
# las hunde). Medido sobre la colección actual (tipo 'lugar'):
#     pool= 15 ->  12 entidades únicas,  2 con coordenadas
#     pool= 60 ->  35 entidades únicas, 18 con coordenadas
#     pool=150 ->  ~66 entidades únicas, ~40 con coordenadas
_POOL_CANDIDATOS: int = 150

# Entradas del tipo 'lugar' que NO son sitios visitables: productos turísticos
# de Civitatis/GetYourGuide y páginas de logística. Compiten por los primeros
# puestos porque su texto se parece mucho a una petición de itinerario, y
# desplazaban a monumentos reales (10 de las 92 entidades de tipo 'lugar').
_PATRONES_RUIDO_LUGAR: tuple[str, ...] = (
    "free tour",
    "tour privado",
    "tour por",
    "visita guiada",
    "mapa:",
    "cómo llegar",
    "como llegar",
    "excursión",
    "excursion",
)


# ---------------------------------------------------------------------------
# Esquemas Pydantic para la salida estructurada del LLM
# ---------------------------------------------------------------------------

class ActividadEstructurada(BaseModel):
    """
    Representa una actividad individual dentro del itinerario.

    Compatible con el diccionario que espera recibir la función
    'formatear_itinerario_a_markdown' del módulo
    'services/formateador_itinerario.py'.

    Campos
    ------
    hora                       : Franja horaria en formato "HH:MM - HH:MM".
    tipo                       : Categoría de la actividad (Literal).
    nombre                     : Nombre del establecimiento o monumento.
    descripcion                : Breve descripción del lugar.
    distancia_desde_anterior_km: Distancia en km desde la actividad anterior.
                                 0.0 para la primera actividad del día.
    advertencia                : True si el horario es ambiguo o no fiable.
    mensaje_horario            : Nota sobre el horario de apertura.
    """

    hora: str = Field(
        description='Franja horaria de la actividad. Formato exacto: "HH:MM - HH:MM". '
                    'Ejemplo: "10:00 - 11:30".',
    )
    tipo: Literal["lugar", "restaurante", "hotel"] = Field(
        description='Categoría del sitio. Solo puede ser "lugar", "restaurante" o "hotel".',
    )
    nombre: str = Field(
        description="Nombre exacto del lugar, monumento o establecimiento.",
    )
    descripcion: str = Field(
        description="Descripción breve (2-4 frases) del lugar. Usa solo la información "
                    "del contexto proporcionado.",
    )
    distancia_desde_anterior_km: float = Field(
        default=0.0,
        description="Distancia en kilómetros desde la actividad anterior de ese día. "
                    "0.0 para la primera actividad.",
    )
    advertencia: bool = Field(
        default=False,
        description="True si el horario del lugar es ambiguo, estacional o no disponible.",
    )
    mensaje_horario: str = Field(
        default="",
        description="Nota sobre el horario de apertura. Vacío si el horario está confirmado.",
    )


class ItinerarioEstructurado(BaseModel):
    """
    Representación completa del plan de viaje generado por el agente.

    La estructura del campo 'dias' es directamente compatible con el
    formateador visual 'services/formateador_itinerario.py':

    {
        "destino": "Jaén",
        "dias": {
            "Sábado": [ ActividadEstructurada, ... ],
            "Domingo": [ ActividadEstructurada, ... ],
        }
    }
    """

    destino: str = Field(
        default="Jaén",
        description="Ciudad o destino del itinerario.",
    )
    dias: dict[str, list[ActividadEstructurada]] = Field(
        description="Diccionario con los días del viaje como claves (ej: 'Sábado', 'Domingo') "
                    "y listas de actividades ordenadas cronológicamente como valores.",
    )


# ---------------------------------------------------------------------------
# Prompt del sistema para el planificador
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT_PLANIFICADOR = """Eres un planificador turístico experto y apasionado de la ciudad de Jaén, España, con décadas de experiencia diseñando rutas culturales y gastronómicas.

Tu misión es generar un itinerario turístico detallado, equilibrado y realista para el turista, usando EXCLUSIVAMENTE los lugares, restaurantes y hoteles que aparecen en el CONTEXTO proporcionado.

MODO DE OPERACIÓN:
{modo_operacion}

REGLAS OBLIGATORIAS:
1. SOLO incluye lugares, restaurantes y hoteles que aparezcan en el CONTEXTO. Nunca inventes sitios.
2. Distribuye las actividades de forma lógica: mañana (monumentos y visitas), mediodía (restaurante), tarde (más visitas), noche (cena y hotel si aplica).
3. Asigna franjas horarias realistas. Ejemplo: monumentos 60-90 min, restaurantes 90 min, hoteles solo al final del día.
4. Si el turista indica preferencias concretas (con niños, movilidad reducida, interés en historia, etc.), tenlas en cuenta.
5. Si el CONTEXTO no tiene suficiente información para algún tipo (ej: no hay hoteles), omite ese tipo sin inventar.
6. La 'descripcion' de cada actividad debe estar extraída del contexto. Sé conciso (2-3 frases).
7. Marca 'advertencia: true' si el horario del lugar no está claramente especificado en el contexto.
8. Responde SIEMPRE en el mismo idioma del turista.
9. HORARIOS REALISTAS DE ESPAÑA (ESTRICTO): Los turistas en España siguen costumbres locales. El Almuerzo/Comida debe agendarse obligatoriamente entre las 14:00h y las 15:30h. La Cena debe agendarse obligatoriamente entre las 21:00h y las 22:30h. Está terminantemente prohibido cenar a las 17:00h o 18:00h, o almorzar a las 11:00h o 12:00h.
10. VARIEDAD GASTRONÓMICA: No repitas el mismo restaurante más de una vez en todo el fin de semana. Si ya recomendaste un local para una comida, busca otro restaurante diferente en el contexto para la siguiente.
11. AGRUPACIÓN CONSECUTIVA: Para evitar que el turista pierda el día yendo de un lado a otro, intenta agrupar las actividades que compartan la misma localización o cercanía en bloques consecutivos (por ejemplo, todo lo que sea en el entorno del Castillo junto, y todo lo del centro histórico junto) antes de cambiar radicalmente de zona.
12. PLANIFICACIÓN COMPLETA: Utiliza los nuevos lugares y restaurantes del contexto para diseñar un itinerario completo. Asegúrate de incluir un almuerzo (14:00h-15:30h) y una cena (21:00h-22:30h) para los días completos, y al menos 2 actividades o monumentos por día distribuidos entre la mañana y la tarde de forma equilibrada. Mantén las descripciones concisas (máximo 15-20 palabras por actividad).
13. COMIDAS: EXACTAMENTE dos comidas por día, ni una más: un almuerzo (14:00h-15:30h) y una cena (21:00h-22:30h). Está PROHIBIDO añadir una tercera actividad de tipo 'restaurante' en el mismo día. El desayuno no se incluye.
14. PROPORCIÓN VISITAS/COMIDAS: cada día debe tener MÁS actividades de tipo 'lugar' que de tipo 'restaurante'. Un itinerario turístico es una sucesión de visitas con dos paradas para comer, no una ruta gastronómica. Como mínimo 3 lugares por día completo.
15. HOTEL: el hotel NO es una actividad turística. Inclúyelo como MUCHO una vez por día, siempre como ÚLTIMA actividad del día y a partir de las 23:00h (después de la cena, nunca pisando su franja). Si el turista no ha pedido alojamiento, omítelo por completo.
16. NO REPETIR: no repitas ninguna entidad (ni lugar, ni restaurante, ni hotel) a lo largo de TODO el itinerario. Tienes suficientes opciones distintas en el CONTEXTO: úsalas. Si te faltan opciones, deja el día más corto antes que repetir o inventar.
17. NOMBRES DE LOS DÍAS: usa SIEMPRE nombres de día de la semana en español y con mayúscula inicial ("Lunes", "Martes", "Sábado", "Domingo"). NUNCA uses identificadores como "dia1", "day1" o "Día 1".

CONTEXTO DE LUGARES DISPONIBLES EN JAÉN:
{contexto}

ITINERARIO EXISTENTE (si está vacío, créalo desde cero):
{itinerario_actual}"""


# ---------------------------------------------------------------------------
# Funciones auxiliares
# ---------------------------------------------------------------------------

def _extraer_ultimo_mensaje_usuario(messages: list) -> str:
    """Devuelve el texto del último HumanMessage del historial."""
    for mensaje in reversed(messages):
        if isinstance(mensaje, HumanMessage):
            return mensaje.content
    return "Quiero un itinerario por Jaén"


_NUMEROS_ESCRITOS: dict[str, int] = {
    "un": 1, "una": 1, "uno": 1,
    "dos": 2, "tres": 3, "cuatro": 4, "cinco": 5, "seis": 6, "siete": 7,
}


def _detectar_num_dias(mensaje: str) -> int:
    """
    Estima cuántos días pide el turista, para dimensionar el contexto.

    Un plan de 3 días necesita muchas más entidades que uno de 1 día; si el
    contexto no crece con la petición, el LLM repite sitios o los inventa.

    Parámetros
    ----------
    mensaje : str  Texto de la petición del turista.

    Retorna
    -------
    int  Número de días estimado, acotado al rango 1-5. Por defecto 1.
    """
    texto = mensaje.lower()

    # "fin de semana" / "finde" son 2 días aunque no aparezca ningún número.
    if "fin de semana" in texto or "finde" in texto:
        return 2

    # Cifras: "3 días", "2 dias".
    coincidencia = re.search(r"(\d+)\s*d[íi]as?", texto)
    if coincidencia:
        return max(1, min(5, int(coincidencia.group(1))))

    # Números escritos: "dos días", "tres jornadas".
    for palabra, valor in _NUMEROS_ESCRITOS.items():
        if re.search(rf"\b{palabra}\s+(d[íi]as?|jornadas?)\b", texto):
            return max(1, min(5, valor))

    return 1


def _es_ruido_lugar(nombre: str) -> bool:
    """
    Indica si una entidad de tipo 'lugar' no es un sitio visitable.

    Filtra productos turísticos (free tours, visitas guiadas contratadas) y
    páginas de logística que están indexadas como 'lugar' pero no pueden ser
    una parada de un itinerario.

    Parámetros
    ----------
    nombre : str  Nombre de la entidad tal y como viene en los metadatos.

    Retorna
    -------
    bool  True si debe descartarse.
    """
    nombre_limpio = nombre.lower()
    return any(patron in nombre_limpio for patron in _PATRONES_RUIDO_LUGAR)


def _construir_contexto_completo(
    query: str,
    lat: float,
    lon: float,
    num_dias: int = 1,
) -> tuple[str, list[str], list[dict]]:
    """
    Recupera chunks de los tres tipos de entidad (lugar, restaurante, hotel)
    y los combina en un único bloque de contexto para el prompt del LLM.

    Parámetros
    ----------
    query    : str   Texto de la petición del turista.
    lat      : float Latitud del punto de referencia.
    lon      : float Longitud del punto de referencia.
    num_dias : int   Días del plan; escala cuántas entidades se ofrecen.

    Retorna
    -------
    tuple[str, list[str], list[dict]]
        - Texto del contexto formateado para el prompt.
        - Lista plana con los textos de todos los chunks (para el estado).
        - Candidatos estructurados {nombre, tipo, texto}, que el validador usa
          para completar los días que el LLM deje a medias.
    """
    # El contexto crece con la duración del plan: si no, un itinerario de
    # 3 días se queda sin sitios y el LLM acaba repitiendo o inventando.
    cupos = {
        "lugar":       min(_MAX_LUGARES,      _LUGARES_POR_DIA     * num_dias),
        "restaurante": min(_MAX_RESTAURANTES, _RESTAURANTES_POR_DIA * num_dias),
        "hotel":       min(_MAX_HOTELES,      2),
    }

    todos_chunks: list[dict] = []
    recuento: dict[str, int] = {}

    for tipo, top_n in cupos.items():
        try:
            chunks = buscar_por_cercania(
                query_texto      = query,
                lat_origen       = lat,
                lon_origen       = lon,
                tipo_entidad     = tipo,
                # Se pide de más para poder descartar ruido sin quedarse corto.
                top_n            = top_n * 2 if tipo == "lugar" else top_n,
                umbral_similitud = 0.0,   # sin umbral: queremos los más cercanos del tipo
                top_k_candidatos = _POOL_CANDIDATOS,
            )

            if tipo == "lugar":
                antes = len(chunks)
                chunks = [c for c in chunks if not _es_ruido_lugar(c["nombre"])]
                if antes != len(chunks):
                    logger.info(
                        "[ItineraryAgent] Descartadas %d entradas no visitables "
                        "(tours, visitas guiadas, logística).", antes - len(chunks)
                    )
                chunks = chunks[:top_n]

            # 'buscar_por_cercania' no devuelve el tipo: se anota aquí porque
            # el validador lo necesita para saber qué puede usar de relleno.
            for chunk in chunks:
                chunk["tipo"] = tipo

            recuento[tipo] = len(chunks)
            todos_chunks.extend(chunks)
        except Exception as exc:
            recuento[tipo] = 0
            logger.warning("[ItineraryAgent] Error recuperando '%s': %s", tipo, exc)

    logger.info(
        "[ItineraryAgent] Contexto para %d día(s): %s (%d entidades en total).",
        num_dias,
        ", ".join(f"{tipo}={n}" for tipo, n in recuento.items()),
        len(todos_chunks),
    )

    if not todos_chunks:
        return "No se ha encontrado información en la base de datos.", [], []

    bloques:    list[str]  = []
    textos:     list[str]  = []
    candidatos: list[dict] = []

    for chunk in todos_chunks:
        distancia_km = chunk["distancia_km"]
        if distancia_km < 1.0:
            dist_str = f"{int(round(distancia_km * 1000))} m del centro"
        else:
            dist_str = f"{round(distancia_km, 1)} km del centro"

        bloques.append(
            f"• [{chunk['nombre']} | {dist_str}]\n  {chunk['texto']}"
        )
        textos.append(chunk["texto"])
        candidatos.append({
            "nombre": chunk["nombre"],
            "tipo":   chunk["tipo"],
            "texto":  chunk["texto"],
        })

    return "\n\n".join(bloques), textos, candidatos


def _itinerario_a_dict(itinerario: ItinerarioEstructurado) -> dict:
    """
    Convierte el modelo Pydantic a un diccionario estándar compatible
    con la función 'formatear_itinerario_a_markdown'.

    Parámetros
    ----------
    itinerario : ItinerarioEstructurado  Modelo generado por el LLM.

    Retorna
    -------
    dict  Diccionario listo para almacenar en 'state["itinerario_actual"]'.
    """
    return {
        "destino": itinerario.destino,
        "dias": {
            dia: [actividad.model_dump() for actividad in actividades]
            for dia, actividades in itinerario.dias.items()
        },
    }


# ---------------------------------------------------------------------------
# Nodo principal del grafo
# ---------------------------------------------------------------------------

def agente_itinerario(state: AgentState) -> dict:
    """
    Nodo LangGraph: Agente Planificador de Itinerarios con salida estructurada.

    Genera o actualiza incrementalmente un plan de viaje por Jaén usando
    RAG sobre ChromaDB y salida JSON garantizada por esquemas Pydantic.

    Parámetros
    ----------
    state : AgentState
        Estado compartido. Se leen:
          - 'messages'          : historial de conversación.
          - 'ubicacion_actual'  : coordenadas del punto de referencia.
          - 'itinerario_actual' : plan previo (puede estar vacío).
          - 'destino'           : ciudad del viaje.

    Retorna
    -------
    dict
        Campos del estado modificados:
          - 'itinerario_actual'   : dict   Plan generado o actualizado.
          - 'contexto_recuperado' : list   Chunks usados como fuente.
          - 'messages'            : list   AIMessage informativo al turista.
    """
    logger.info("[ItineraryAgent] Iniciando planificación de itinerario...")

    # -- 1. Extraer datos del estado ----------------------------------------
    mensaje_usuario  = _extraer_ultimo_mensaje_usuario(state["messages"])
    ubicacion        = state.get("ubicacion_actual", {"lat": 37.765, "lon": -3.790})
    lat_ref          = ubicacion.get("lat", 37.765)
    lon_ref          = ubicacion.get("lon", -3.790)
    destino          = state.get("destino", "Jaén")
    itinerario_previo = state.get("itinerario_actual", {})

    # -- 2. Determinar modo de operación (nuevo vs. edición) ----------------
    hay_itinerario_previo = bool(
        itinerario_previo.get("dias")
    )
    if hay_itinerario_previo:
        modo_operacion = (
            "MODO EDICIÓN: Ya existe un itinerario. El turista quiere modificarlo. "
            "Analiza sus comentarios y actualiza solo las partes necesarias. "
            "Conserva el resto del plan intacto."
        )
        logger.info("[ItineraryAgent] Modo EDICIÓN — itinerario existente detectado.")
    else:
        modo_operacion = (
            "MODO CREACIÓN: No existe itinerario previo. Crea el plan desde cero "
            "con las actividades más relevantes del contexto."
        )
        logger.info("[ItineraryAgent] Modo CREACIÓN — generando itinerario nuevo.")

    # -- 3. Recuperación de contexto desde ChromaDB (lugares + rest. + hotel) -
    num_dias = _detectar_num_dias(mensaje_usuario)
    logger.info(
        "[ItineraryAgent] Recuperando contexto multi-tipo de ChromaDB "
        "(%d día(s) detectado(s))...", num_dias
    )
    contexto_texto, textos_chunks, candidatos = _construir_contexto_completo(
        query    = mensaje_usuario,
        lat      = lat_ref,
        lon      = lon_ref,
        num_dias = num_dias,
    )

    # -- 4. Instanciar el LLM con salida estructurada -----------------------
    # Temperature=0.1 maximiza la adherencia al esquema Pydantic y al contexto,
    # reduciendo al mínimo la probabilidad de alucinaciones o nombres inventados.
    llm = ChatOpenAI(
        model      = _MODEL_CHAT,
        base_url   = os.getenv("URL_ALEMANIA"),
        api_key    = os.getenv("TOKEN"),
        temperature= 0.1,
        # Un plan de 3-5 días con más paradas ocupa bastante más JSON que antes;
        # con 3500 se truncaba la respuesta y fallaba el json.loads.
        max_tokens = 6000,
        timeout    = 180,
    )

    # -- 6. Construir el prompt con todos los ingredientes ------------------
    system_message = SystemMessage(
        content=_SYSTEM_PROMPT_PLANIFICADOR.format(
            modo_operacion   = modo_operacion,
            contexto         = contexto_texto,
            itinerario_actual= (
                str(itinerario_previo) if hay_itinerario_previo else "(vacío)"
            ),
        )
    )

    # Solo los últimos 6 mensajes para no saturar el contexto del planificador
    mensajes_recientes = list(state["messages"])[-6:]
    mensajes_para_llm = [system_message] + mensajes_recientes

    # -- 7. Invocar el planificador con doble estrategia --------------------
    # Intento 1: petición de JSON en texto plano + validación Pydantic manual.
    # Intento 2 (repliegue): with_structured_output.
    #
    # El orden está invertido a propósito. Apertus-8B falla de forma SISTEMÁTICA
    # con 'with_structured_output' sobre este esquema: agota los max_tokens
    # generando la gramática restringida y devuelve
    # "Could not parse response content as the length limit was reached".
    # Cuando iba primero, cada itinerario costaba dos llamadas al LLM (una de
    # ellas siempre desperdiciada) y duplicaba la latencia. El parseo manual,
    # en cambio, acierta de forma consistente. Se conserva el structured output
    # como red de seguridad por si se cambia a un modelo que sí lo soporte.
    itinerario_generado: ItinerarioEstructurado | None = None

    # --- Intento 1: JSON en texto plano + validación Pydantic manual ---
    prompt_json = SystemMessage(
        content=(
            _SYSTEM_PROMPT_PLANIFICADOR.format(
                modo_operacion   = modo_operacion,
                contexto         = contexto_texto,
                itinerario_actual= (
                    str(itinerario_previo) if hay_itinerario_previo else "(vacío)"
                ),
            )
            + "\n\nRESPONDE ÚNICAMENTE con un bloque JSON válido, "
            "sin texto adicional antes ni después. "
            "El JSON debe tener la estructura:\n"
            '{"destino": "Jaén", "dias": {"NombreDia": [{"hora": "HH:MM - HH:MM", '
            '"tipo": "lugar|restaurante|hotel", "nombre": "...", '
            '"descripcion": "...", "distancia_desde_anterior_km": 0.0, '
            '"advertencia": false, "mensaje_horario": ""}]}}'
        )
    )
    try:
        respuesta_raw = llm.invoke([prompt_json] + mensajes_recientes)
        texto_json = respuesta_raw.content.strip()

        # Extraer el bloque JSON aunque venga con texto alrededor
        inicio = texto_json.find("{")
        fin    = texto_json.rfind("}") + 1
        if inicio != -1 and fin > inicio:
            texto_json = texto_json[inicio:fin]

        datos = json.loads(texto_json)
        itinerario_generado = ItinerarioEstructurado.model_validate(datos)
        logger.info(
            "[ItineraryAgent] Itinerario generado (intento 1 / parseo manual): %d día(s).",
            len(itinerario_generado.dias),
        )
    except Exception as exc_1:
        logger.warning(
            "[ItineraryAgent] Parseo manual de JSON falló: %s. "
            "Intentando con salida estructurada...", exc_1
        )

    # --- Intento 2 (repliegue): salida estructurada con esquema Pydantic ---
    if itinerario_generado is None:
        try:
            planificador = llm.with_structured_output(ItinerarioEstructurado)
            itinerario_generado = planificador.invoke(mensajes_para_llm)
            logger.info(
                "[ItineraryAgent] Itinerario generado (intento 2 / structured output): "
                "%d día(s).", len(itinerario_generado.dias),
            )
        except Exception as exc_2:
            logger.error(
                "[ItineraryAgent] Ambos intentos fallaron. Último error: %s", exc_2
            )
            mensaje_error = AIMessage(
                content=(
                    "Lo siento, ha ocurrido un problema técnico al generar el itinerario. "
                    "Por favor, inténtalo de nuevo o simplifica tu petición "
                    "(por ejemplo: \"hazme un itinerario de 1 día por Jaén\")."
                )
            )
            return {
                "itinerario_actual":    itinerario_previo,
                "contexto_recuperado":  textos_chunks,
                "candidatos_itinerario": candidatos,
                "messages":             [mensaje_error],
            }

    # -- 7. Convertir el modelo Pydantic a dict estándar --------------------
    # Las distancias entre paradas NO se calculan aquí: el nodo validador
    # reordena y depura el plan a continuación, así que cualquier distancia
    # calculada ahora dejaría de corresponder con la ruta final. Es el
    # validador, último nodo del grafo, quien las rellena.
    itinerario_dict = _itinerario_a_dict(itinerario_generado)

    # -- 8. Construir mensaje informativo para el turista -------------------
    dias_generados = list(itinerario_dict["dias"].keys())
    num_actividades = sum(
        len(actvs) for actvs in itinerario_dict["dias"].values()
    )

    if hay_itinerario_previo:
        contenido_aviso = (
            f"✅ He actualizado tu itinerario por **{destino}** "
            f"con los cambios solicitados. "
            f"El plan cubre **{len(dias_generados)} día(s)** "
            f"({', '.join(dias_generados)}) con {num_actividades} actividades en total."
        )
    else:
        contenido_aviso = (
            f"✅ He generado tu itinerario por **{destino}** "
            f"para **{len(dias_generados)} día(s)** "
            f"({', '.join(dias_generados)}) con {num_actividades} actividades. "
            f"¡Espero que disfrutes la visita! Puedes pedirme cambios cuando quieras."
        )

    logger.info("[ItineraryAgent] Completado. %s", contenido_aviso[:80])

    # -- 9. Devolver únicamente los campos modificados del estado -----------
    return {
        "itinerario_actual":     itinerario_dict,
        "contexto_recuperado":   textos_chunks,
        "candidatos_itinerario": candidatos,
        "messages":              [AIMessage(content=contenido_aviso)],
    }
