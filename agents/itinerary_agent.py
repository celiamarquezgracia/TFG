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
    valida con Pydantic, reintentando hasta tres veces. No se usa
    'with_structured_output': Apertus-8B agota los max_tokens con este esquema
    y tarda más de un minuto en fracasar (ver §7 del nodo).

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
import time
import unicodedata
from typing import Literal

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from agents.state import AgentState
from services.formateador_itinerario import (
    ID_MENSAJE_ITINERARIO,
    resumen_itinerario,
)
from services.edicion_itinerario import (
    nombres_del_plan,
    parada_rechazada,
    quitar_parada,
)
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
_LUGARES_POR_DIA:     int = 8
_RESTAURANTES_POR_DIA: int = 3

# Topes absolutos, para no saturar la ventana de contexto en planes muy largos.
_MAX_LUGARES:      int = 24
_MAX_RESTAURANTES: int = 10
_MAX_HOTELES:      int = 4

# Cuántas entidades de cada tipo se le enseñan AL MODELO, por día de plan.
#
# Es un número distinto del que se recupera, y a propósito. El planificador
# aprovecha muy pocas de las que se le ofrecen —en una ejecución real, 4
# paradas para un plan de tres días— y quien acaba llenando los días es el
# validador, tirando de 'candidatos_itinerario'. Así que la bolsa de relleno
# puede crecer sin que crezca el prompt.
#
# Y el prompt NO puede crecer: el despliegue rechaza la petición de entrada
# cuando la suma del contexto y 'max_tokens' se pasa, y devuelve un 502 del
# proxy que parece una caída de infraestructura. Estos son exactamente los
# valores con los que se recuperaba antes de ampliar la bolsa, de modo que el
# prompt queda igual de grande que estaba.
_EN_PROMPT_POR_DIA: dict[str, int] = {
    "lugar":       5,
    "restaurante": 3,
    "hotel":       2,
}

_MAX_EN_PROMPT: dict[str, int] = {
    "lugar":       18,
    "restaurante": 10,
    "hotel":        2,
}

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
        default="",
        description="Se deja vacío: la rellena el validador con el texto del chunk.",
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

# Un fin de semana turístico abarca de viernes a domingo.
_DIAS_FIN_DE_SEMANA: tuple[str, ...] = ("Viernes", "Sábado", "Domingo")

# Los siete días, en orden, para reconocerlos cuando el turista los nombra uno
# a uno ("para viernes por la tarde y sábado completo"). Se guardan sin acentos
# porque el texto se normaliza antes de compararlo.
_DIAS_SEMANA: tuple[tuple[str, str], ...] = (
    ("lunes",     "Lunes"),
    ("martes",    "Martes"),
    ("miercoles", "Miércoles"),
    ("jueves",    "Jueves"),
    ("viernes",   "Viernes"),
    ("sabado",    "Sábado"),
    ("domingo",   "Domingo"),
)


def _sin_acentos(texto: str) -> str:
    """Devuelve el texto en minúsculas y sin tildes ni diacríticos."""
    return "".join(
        c for c in unicodedata.normalize("NFD", texto.lower())
        if unicodedata.category(c) != "Mn"
    )


def _dias_nombrados(texto: str) -> list[str]:
    """
    Devuelve los días de la semana que el turista nombra, en orden natural.

    Se buscan en el orden de la semana y no en el de aparición en la frase,
    porque el plan tiene que ir de lunes a domingo aunque el turista los cite
    al revés ("el sábado y el viernes").

    Parámetros
    ----------
    texto : str  Petición del turista, ya en minúsculas y sin acentos.

    Retorna
    -------
    list[str]  Nombres con su forma de presentación, sin repetir.
    """
    return [
        presentable
        for clave, presentable in _DIAS_SEMANA
        if re.search(rf"\b{clave}\b", texto)
    ]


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

    # Un fin de semana turístico en España es viernes, sábado y domingo: se
    # llega el viernes por la tarde y se vuelve el domingo. Contarlo como dos
    # días dejaba fuera una jornada entera del plan.
    if "fin de semana" in texto or "finde" in texto:
        return len(_DIAS_FIN_DE_SEMANA)

    # Cifras: "3 días", "2 dias".
    coincidencia = re.search(r"(\d+)\s*d[íi]as?", texto)
    if coincidencia:
        return max(1, min(5, int(coincidencia.group(1))))

    # Números escritos: "dos días", "tres jornadas".
    for palabra, valor in _NUMEROS_ESCRITOS.items():
        if re.search(rf"\b{palabra}\s+(d[íi]as?|jornadas?)\b", texto):
            return max(1, min(5, valor))

    # Días nombrados uno a uno: "para viernes por la tarde y sábado completo".
    # Sin esto la petición se tomaba como de UN solo día y el turista recibía
    # medio plan: el sábado entero desaparecía sin ningún aviso.
    nombrados = _dias_nombrados(_sin_acentos(texto))
    if nombrados:
        return max(1, min(5, len(nombrados)))

    return 1


def _extraer_json(texto: str) -> dict | None:
    """
    Aísla y parsea el bloque JSON de una respuesta, aunque venga con adornos.

    Parámetros
    ----------
    texto : str  Contenido devuelto por el modelo.

    Retorna
    -------
    dict | None  El objeto parseado, o None si no hay JSON aprovechable.
    """
    if not texto:
        return None

    limpio = texto.strip()

    # Vallas de bloque de código, que el modelo añade a menudo.
    if limpio.startswith("```"):
        limpio = re.sub(r"^```(?:json)?\s*", "", limpio)
        limpio = re.sub(r"\s*```$", "", limpio)

    inicio = limpio.find("{")
    fin    = limpio.rfind("}") + 1
    if inicio == -1 or fin <= inicio:
        return None

    try:
        return json.loads(limpio[inicio:fin])
    except json.JSONDecodeError:
        return None


def _generar_plan(llm, mensajes, intentos: int = 3):
    """
    Pide el itinerario al modelo y lo valida, reintentando si algo falla.

    La clave está en que el reintento cubre la generación Y el parseo como una
    sola unidad. Antes solo se reintentaba ante excepciones, y el fallo más
    frecuente no lanza ninguna: el modelo responde con contenido VACÍO. Eso se
    veía como 'Expecting value: line 1 column 1 (char 0)' y saltaba de
    inmediato al repliegue de 'with_structured_output', que en este modelo
    agota los max_tokens y tarda más de un minuto en fracasar. Reintentar la
    llamada barata es mucho mejor que caer en la cara.

    Se reintenta ante:
      - Excepciones de red o del proxy (502, conexión cortada).
      - Respuestas vacías o sin JSON aprovechable.
      - JSON que no valida contra el esquema.

    Parámetros
    ----------
    llm      : ChatOpenAI  Cliente ya configurado.
    mensajes : list        Mensajes a enviar.
    intentos : int         Número máximo de llamadas.

    Retorna
    -------
    ItinerarioEstructurado | None  El plan, o None si se agotan los intentos.
    """
    espera = 2.0

    for intento in range(1, intentos + 1):
        motivo: str

        try:
            respuesta = llm.invoke(mensajes)
            datos     = _extraer_json(getattr(respuesta, "content", "") or "")

            if datos is None:
                # Se distingue el caso para no confundir diagnósticos: una
                # respuesta larga que no parsea casi siempre es un JSON
                # truncado por agotar los max_tokens, no una respuesta vacía.
                bruto  = getattr(respuesta, "content", "") or ""
                motivo = (
                    "respuesta vacía"
                    if not bruto.strip()
                    else f"JSON ilegible o truncado ({len(bruto)} caracteres, "
                         f"fin='{(respuesta.response_metadata or {}).get('finish_reason')}')"
                )
            else:
                try:
                    return ItinerarioEstructurado.model_validate(datos)
                except Exception as exc_val:
                    motivo = f"JSON no válido para el esquema ({exc_val})"

        except Exception as exc:
            motivo = f"{type(exc).__name__}: {str(exc)[:120]}"

        if intento == intentos:
            logger.error(
                "[ItineraryAgent] Agotados los %d intentos. Último motivo: %s",
                intentos, motivo,
            )
            return None

        logger.warning(
            "[ItineraryAgent] Intento %d/%d sin éxito (%s). Reintentando en %.0f s...",
            intento, intentos, motivo, espera,
        )
        time.sleep(espera)
        espera *= 2   # 2 s, 4 s

    return None


def _nombres_dias_esperados(mensaje: str, num_dias: int) -> list[str] | None:
    """
    Devuelve los nombres de día que debe tener el plan, si se pueden deducir.

    Cuando el turista pide "un fin de semana" el plan tiene que ir de viernes a
    domingo. El LLM no lo respeta: llama a los días 'Lunes'/'Martes' o incluso
    'dia1'. Como es una decisión determinista, se impone después en lugar de
    confiar en el prompt.

    Parámetros
    ----------
    mensaje  : str  Texto de la petición del turista.
    num_dias : int  Días detectados en esa misma petición.

    Retorna
    -------
    list[str] | None
        Nombres a usar, o None si no hay motivo para imponer ninguno (en cuyo
        caso se respeta lo que haya decidido el modelo).
    """
    texto = mensaje.lower()

    if ("fin de semana" in texto or "finde" in texto) and num_dias == len(_DIAS_FIN_DE_SEMANA):
        return list(_DIAS_FIN_DE_SEMANA)

    # Si el turista los ha nombrado, se usan sus nombres: pedir "viernes y
    # sábado" y recibir "Día 1" y "Día 2" desconcierta, y el modelo los bautiza
    # a su antojo.
    nombrados = _dias_nombrados(_sin_acentos(texto))
    if len(nombrados) == num_dias:
        return nombrados

    return None


def _ajustar_dias(
    itinerario: ItinerarioEstructurado,
    num_dias: int,
    nombres: list[str] | None,
) -> tuple[ItinerarioEstructurado, int]:
    """
    Recorta el plan a los días pedidos y, si procede, los renombra.

    El modelo no respeta la duración solicitada: ante "organízame un fin de
    semana" llegó a devolver SIETE días. Recortar es imprescindible antes de
    renombrar; si solo se renombran los primeros, los sobrantes se quedan con
    su nombre original y aparece un 'Jueves' detrás del domingo (y además
    algunos colisionan con los nombres nuevos y se pisan entre sí).

    Parámetros
    ----------
    itinerario : ItinerarioEstructurado  Plan recién generado.
    num_dias   : int                     Días que pidió el turista.
    nombres    : list[str] | None        Nombres a imponer, si se deducen.

    Retorna
    -------
    tuple[ItinerarioEstructurado, int]  Plan ajustado y días descartados.
    """
    dias_actuales = list(itinerario.dias.items())
    if not dias_actuales:
        return itinerario, 0

    conservados = dias_actuales[:max(1, num_dias)]
    descartados = len(dias_actuales) - len(conservados)

    ajustados: dict[str, list] = {}
    for i, (clave, actividades) in enumerate(conservados):
        nueva = nombres[i] if nombres and i < len(nombres) else clave
        ajustados[nueva] = actividades

    itinerario.dias = ajustados
    return itinerario, descartados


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

    # Todo lo recuperado va a 'candidatos' —de ahí rellena el validador— pero
    # solo las primeras de cada tipo entran en el prompt. Las listas vienen
    # ordenadas por cercanía, así que al modelo se le enseñan las más próximas.
    tope_prompt = {
        tipo: min(_MAX_EN_PROMPT[tipo], _EN_PROMPT_POR_DIA[tipo] * num_dias)
        for tipo in _EN_PROMPT_POR_DIA
    }
    en_prompt: dict[str, int] = {}

    for chunk in todos_chunks:
        tipo = chunk["tipo"]
        candidatos.append({
            "nombre": chunk["nombre"],
            "tipo":   tipo,
            "texto":  chunk["texto"],
        })

        vistas = en_prompt.get(tipo, 0)
        if vistas >= tope_prompt.get(tipo, 0):
            continue
        en_prompt[tipo] = vistas + 1

        distancia_km = chunk["distancia_km"]
        if distancia_km < 1.0:
            dist_str = f"{int(round(distancia_km * 1000))} m del centro"
        else:
            dist_str = f"{round(distancia_km, 1)} km del centro"

        bloques.append(
            f"• [{chunk['nombre']} | {dist_str}]\n  {chunk['texto']}"
        )
        textos.append(chunk["texto"])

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
    num_dias_pedidos = _detectar_num_dias(mensaje_usuario)

    # En modo edición hay que dimensionar el contexto para el itinerario
    # COMPLETO, no solo para los días que se añaden ahora. Si no, al pedir
    # "añade el sábado" se recuperaba contexto para un día, pero las entidades
    # ya gastadas el viernes no se pueden reutilizar y el día nuevo se quedaba
    # con dos actividades sueltas.
    dias_previos = len(itinerario_previo.get("dias") or {}) if hay_itinerario_previo else 0
    num_dias = min(5, dias_previos + num_dias_pedidos)

    logger.info(
        "[ItineraryAgent] Recuperando contexto multi-tipo de ChromaDB "
        "(%d día(s) previos + %d pedidos = contexto para %d)...",
        dias_previos, num_dias_pedidos, num_dias,
    )
    contexto_texto, textos_chunks, candidatos = _construir_contexto_completo(
        query    = mensaje_usuario,
        lat      = lat_ref,
        lon      = lon_ref,
        num_dias = num_dias,
    )

    # -- 3.bis Quitar una parada concreta, sin pasar por el modelo ----------
    # Pedir "cambia La Espuela por otro restaurante" no funcionaba: el modelo
    # contesta en prosa en lugar de JSON, los tres intentos fallan y el turno
    # muere a los 48 s con un error de servidor, dejando el plan igual.
    #
    # No hace falta el modelo para esto. Quitar la parada es una operación
    # exacta, y rellenar el hueco ya lo sabe hacer el validador con los
    # candidatos recuperados: es lo mismo que ocurre cuando el turista dice
    # "quita X", que sí funcionaba. Así que se resuelve aquí y el turno pasa
    # de 48 s a menos de uno, porque no queda ninguna llamada al servidor.
    #
    # El validador detecta por su cuenta el mismo rechazo, de modo que no
    # repondrá la parada que se acaba de retirar.
    if hay_itinerario_previo:
        parada = parada_rechazada(mensaje_usuario, nombres_del_plan(itinerario_previo))
        if parada:
            logger.info(
                "[ItineraryAgent] Sustitución directa: se retira '%s' y se deja "
                "que el validador recomponga el día.", parada,
            )
            itinerario_editado = quitar_parada(itinerario_previo, parada)
            itinerario_editado["destino"] = destino
            itinerario_editado["edicion"] = True

            return {
                "itinerario_actual":     itinerario_editado,
                "contexto_recuperado":   textos_chunks,
                "candidatos_itinerario": candidatos,
                "messages": [AIMessage(
                    content=resumen_itinerario(
                        destino,
                        itinerario_editado.get("dias", {}),
                        actualizado=True,
                    ),
                    id=ID_MENSAJE_ITINERARIO,
                )],
            }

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
        # NO subir de aquí. El despliegue del modelo rechaza la petición de
        # entrada cuando 'max_tokens' es demasiado alto: devuelve un error del
        # servidor en 0,1-0,3 s (que el proxy disfraza de "502 Proxy Error", lo
        # cual despista bastante). Medido con este mismo prompt:
        #     max_tokens=6000 -> 0/3 peticiones correctas
        #     max_tokens=4000 -> 1/3
        #     max_tokens=2500 -> 3/3
        #     max_tokens=1500 -> 3/3
        # Un itinerario real ocupa entre 690 y 1.500 tokens de salida, así que
        # 2500 deja margen de sobra. Si algún día hace falta más longitud, hay
        # que generar por días en varias llamadas, no ampliar este número.
        max_tokens = 2500,
        # Medido contra este endpoint: una generación sana de este prompt
        # (8.584 caracteres) tarda 6,1 s de media, y el turno completo con
        # recuperación y validación ronda los 20 s. 60 s deja un margen de
        # sobra y, como un 502 del proxy consume el tiempo de espera entero
        # antes de manifestarse, acota el peor caso de un turno fallido a unos
        # 3 minutos en vez de 4,5.
        timeout    = 60,
        # Sin reintentos internos: los gestiona '_generar_plan', que además
        # sabe reintentar cuando la respuesta llega vacía. Con los dos niveles
        # activos se multiplicaban (3 intentos propios x 3 llamadas internas =
        # 9 peticiones) y un turno con el servidor caído llegó a durar 435 s.
        max_retries= 0,
        # Sin streaming a propósito: se probó y no aportaba nada (16,8 s sin él
        # frente a 17,8 s con él contra este mismo endpoint), así que no
        # compensa mantener una variable más en un camino que ya es frágil.
    )

    # Solo los últimos 6 mensajes para no saturar el contexto del planificador
    # Solo los mensajes del TURISTA, nunca las respuestas del asistente.
    # El modelo imita el formato que ve: con una respuesta en prosa delante
    # ("✅ He generado tu itinerario...", o el propio aviso de error) deja de
    # devolver JSON y contesta también en prosa, con lo que la generación falla.
    # Y se realimenta: un fallo mete su mensaje de error en el historial y
    # provoca el siguiente. Medido con el mismo prompt y la misma pregunta:
    #     historial con la prosa del asistente -> 0 de 4 respuestas con JSON
    #     historial solo con lo que escribe el turista -> 4 de 4
    # El itinerario previo ya viaja en el prompt de sistema, así que las
    # respuestas del asistente no aportaban nada más que ruido.
    mensajes_recientes = [
        m for m in list(state["messages"])[-8:] if isinstance(m, HumanMessage)
    ][-3:]

    # -- 7. Invocar el planificador ----------------------------------------
    # Se pide JSON en texto plano y se valida con Pydantic, reintentando hasta
    # tres veces. NO se usa 'with_structured_output': Apertus-8B falla con él
    # de forma sistemática sobre este esquema —agota los max_tokens generando
    # la gramática restringida y devuelve "Could not parse response content as
    # the length limit was reached"— y tarda más de un minuto en fracasar. Se
    # mantuvo un tiempo como repliegue, pero en la práctica solo servía para
    # convertir un fallo rápido y recuperable en una espera larga que terminaba
    # igual de mal, así que el reintento de la llamada barata lo sustituye.
    prompt_json = SystemMessage(
        content=(
            _SYSTEM_PROMPT_PLANIFICADOR.format(
                modo_operacion   = modo_operacion,
                contexto         = contexto_texto,
                itinerario_actual= (
                    str(itinerario_previo) if hay_itinerario_previo else "(vacío)"
                ),
            )
            # Se piden SOLO tres campos por parada. Los demás (descripción,
            # distancia, advertencias) los rellena el validador a partir de los
            # chunks recuperados, así que hacérselos escribir al modelo solo
            # servía para alargar la respuesta. Y esa longitud era el problema:
            # con la descripción incluida, un fin de semana generaba más de
            # 9.000 caracteres, agotaba los max_tokens y devolvía un JSON
            # cortado a la mitad ('finish_reason: length'), que al no cerrar la
            # llave hacía fallar el parseo. Además, las descripciones salen
            # ahora del texto original en vez de la paráfrasis de un 8B.
            + "\n\nRESPONDE ÚNICAMENTE con un bloque JSON válido, "
            "sin texto adicional antes ni después, y SIN descripciones. "
            "Cada parada lleva exactamente tres campos. Estructura:\n"
            '{"destino": "Jaén", "dias": {"NombreDia": [{"hora": "HH:MM - HH:MM", '
            '"tipo": "lugar|restaurante|hotel", "nombre": "..."}]}}\n'
            "Sé lo más breve posible: no añadas ningún campo más."
        )
    )
    itinerario_generado = _generar_plan(llm, [prompt_json] + mensajes_recientes)

    if itinerario_generado is None:
        mensaje_error = AIMessage(
            content=(
                "Lo siento, no he podido generar el itinerario: el servidor de "
                "modelos no está respondiendo correctamente ahora mismo. "
                "Vuelve a intentarlo en unos segundos."
            )
        )
        return {
            "itinerario_actual":    itinerario_previo,
            "contexto_recuperado":  textos_chunks,
            "candidatos_itinerario": candidatos,
            "messages":             [mensaje_error],
        }

    logger.info(
        "[ItineraryAgent] Itinerario generado: %d día(s).",
        len(itinerario_generado.dias),
    )

    # -- 7. Ajustar el plan a los días realmente pedidos --------------------
    # Solo en creación: al editar hay que respetar los días que ya existían y
    # los que el turista esté añadiendo ahora.
    if not hay_itinerario_previo:
        nombres = _nombres_dias_esperados(mensaje_usuario, num_dias_pedidos)
        itinerario_generado, sobrantes = _ajustar_dias(
            itinerario_generado, num_dias_pedidos, nombres
        )
        if sobrantes:
            logger.info(
                "[ItineraryAgent] %d día(s) de más descartados: se pidieron %d.",
                sobrantes, num_dias_pedidos,
            )
        if nombres:
            logger.info("[ItineraryAgent] Días renombrados a: %s", ", ".join(nombres))

    # -- 8. Convertir el modelo Pydantic a dict estándar --------------------
    # Las distancias entre paradas NO se calculan aquí: el nodo validador
    # reordena y depura el plan a continuación, así que cualquier distancia
    # calculada ahora dejaría de corresponder con la ruta final. Es el
    # validador, último nodo del grafo, quien las rellena.
    itinerario_dict = _itinerario_a_dict(itinerario_generado)

    # -- 8. Construir mensaje informativo para el turista -------------------
    # Este mensaje es PROVISIONAL: cuenta las paradas del borrador, y el
    # validador todavía va a completar los días que el LLM ha dejado a medias.
    # Se emite con un id fijo para que el validador lo sustituya con el
    # recuento definitivo en lugar de añadir un segundo mensaje.
    # El modo viaja DENTRO del itinerario porque el validador vuelve a redactar
    # este mensaje y no tiene otra forma de saber si el turista pedía un plan
    # nuevo o una edición: para cuando se ejecuta, 'itinerario_actual' ya es el
    # plan recién generado y el anterior se ha perdido.
    itinerario_dict["edicion"] = hay_itinerario_previo

    contenido_aviso = resumen_itinerario(
        destino, itinerario_dict["dias"], actualizado=hay_itinerario_previo
    )

    logger.info("[ItineraryAgent] Completado. %s", contenido_aviso[:80])

    # -- 9. Devolver únicamente los campos modificados del estado -----------
    return {
        "itinerario_actual":     itinerario_dict,
        "contexto_recuperado":   textos_chunks,
        "candidatos_itinerario": candidatos,
        "messages":              [
            AIMessage(content=contenido_aviso, id=ID_MENSAJE_ITINERARIO)
        ],
    }
