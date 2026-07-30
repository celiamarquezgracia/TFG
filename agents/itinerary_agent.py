"""
agents/itinerary_agent.py
==========================
Nodo 4 del grafo LangGraph: Agente Planificador de Itinerarios (Ruta C).

Este nodo se activa cuando el router detecta la intención
'planificar_itinerario': el turista quiere construir un plan de viaje
estructurado con actividades organizadas por días y horarios.

Características principales:
------------------------------
  - SALIDA ESTRUCTURADA   : usa 'with_structured_output' con esquemas
    Pydantic para garantizar que el LLM genere SIEMPRE un JSON válido y
    compatible con el formateador visual de itinerarios.

  - PLANIFICACIÓN RAG     : recupera información de ChromaDB sobre lugares,
    restaurantes y hoteles de Jaén para que el plan se base en datos reales
    y no en conocimiento genérico del modelo.

  - MODO INCREMENTAL      : si ya existe un itinerario en el estado, el
    agente actúa en modo edición (añade, modifica o elimina actividades
    según los comentarios del turista) en lugar de empezar desde cero.

  - DISTANCIAS CALCULADAS : tras la generación del plan, un paso de
    post-procesado calcula las distancias reales (Haversine) entre paradas
    consecutivas usando las coordenadas de los metadatos de ChromaDB.

Dependencias:
-------------
  - langchain-openai  >= 1.1.0
  - langchain-core    >= 1.2.0
  - pydantic          >= 2.0
  - chromadb          == 0.4.14  (versión fijada del proyecto)
  - python-dotenv     >= 0.21.0
  - services.motor_busqueda_geo (módulo propio)
  - services.geo_utils          (módulo propio)
"""

import json
import logging
import os
from typing import Literal

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from agents.state import AgentState
from services.geo_utils import calcular_distancia_haversine
from services.motor_busqueda_geo import (
    buscar_por_cercania,
    _get_coleccion,
)

load_dotenv()

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuración
# ---------------------------------------------------------------------------

_MODEL_CHAT: str = "15 - Apertus-8B-Instruct-2509 - A new swiss model from September 2025"

# Chunks a recuperar por tipo de entidad para construir el contexto del plan.
# Valores reducidos para minimizar la carga del LLM y mejorar la latencia.
_TOP_N_LUGARES:      int = 4
_TOP_N_RESTAURANTES: int = 6
_TOP_N_HOTELES:      int = 3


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


def _construir_contexto_completo(
    query: str,
    lat: float,
    lon: float,
) -> tuple[str, list[str]]:
    """
    Recupera chunks de los tres tipos de entidad (lugar, restaurante, hotel)
    y los combina en un único bloque de contexto para el prompt del LLM.

    Parámetros
    ----------
    query : str   Texto de la petición del turista.
    lat   : float Latitud del punto de referencia.
    lon   : float Longitud del punto de referencia.

    Retorna
    -------
    tuple[str, list[str]]
        - Texto del contexto formateado.
        - Lista plana con los textos de todos los chunks (para el estado).
    """
    todos_chunks: list[dict] = []

    for tipo, top_n in [
        ("lugar",       _TOP_N_LUGARES),
        ("restaurante", _TOP_N_RESTAURANTES),
        ("hotel",       _TOP_N_HOTELES),
    ]:
        try:
            chunks = buscar_por_cercania(
                query_texto      = query,
                lat_origen       = lat,
                lon_origen       = lon,
                tipo_entidad     = tipo,
                top_n            = top_n,
                umbral_similitud = 0.0,   # sin umbral: queremos los más cercanos del tipo
            )
            todos_chunks.extend(chunks)
        except Exception as exc:
            logger.warning("[ItineraryAgent] Error recuperando '%s': %s", tipo, exc)

    if not todos_chunks:
        return "No se ha encontrado información en la base de datos.", []

    bloques: list[str] = []
    textos:  list[str] = []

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

    return "\n\n".join(bloques), textos


def _construir_mapa_coordenadas() -> dict[str, tuple[float, float]]:
    """
    Consulta ChromaDB y devuelve un diccionario {nombre_entidad → (lat, lon)}.

    Se usa para el cálculo post-generación de distancias entre paradas.
    Las claves se normalizan a minúsculas para facilitar la búsqueda.

    Retorna
    -------
    dict[str, tuple[float, float]]
        Mapa de nombres a coordenadas. Vacío si la consulta falla.
    """
    # Se reutiliza la colección singleton del motor de búsqueda en lugar de
    # abrir un segundo PersistentClient: además de ser más rápido, evita
    # duplicar el cliente de ChromaDB, algo desaconsejado en la 0.4.x porque
    # el índice HNSW vive en memoria.
    try:
        coleccion  = _get_coleccion()
        resultados = coleccion.get(include=["metadatas"])

        mapa: dict[str, tuple[float, float]] = {}
        for meta in resultados.get("metadatas", []):
            nombre = meta.get("nombre_entidad", "")
            lat    = meta.get("latitud")
            lon    = meta.get("longitud")
            if nombre and lat is not None and lon is not None:
                mapa[nombre.lower()] = (float(lat), float(lon))
        return mapa

    except Exception as exc:
        logger.warning("[ItineraryAgent] No se pudo construir mapa de coords: %s", exc)
        return {}


def _calcular_distancias_inter_paradas(
    itinerario: ItinerarioEstructurado,
    mapa_coords: dict[str, tuple[float, float]],
) -> ItinerarioEstructurado:
    """
    Enriquece el itinerario calculando las distancias reales entre paradas
    consecutivas mediante la fórmula de Haversine.

    Si no se encuentran coordenadas para un lugar en el mapa, la distancia
    queda a 0.0 y se marca sin advertencia (no bloquea el flujo).

    Parámetros
    ----------
    itinerario  : ItinerarioEstructurado  Plan generado por el LLM.
    mapa_coords : dict                    Lookup de coordenadas de ChromaDB.

    Retorna
    -------
    ItinerarioEstructurado  El mismo itinerario con 'distancia_desde_anterior_km'
                            calculado para cada actividad.
    """
    for nombre_dia, actividades in itinerario.dias.items():
        coords_anterior: tuple[float, float] | None = None

        for actividad in actividades:
            # Buscar coordenadas normalizando el nombre
            nombre_key = actividad.nombre.lower()
            coords = mapa_coords.get(nombre_key)

            # Fallback: buscar por coincidencia parcial si no hay exacta
            if coords is None:
                for clave, valor in mapa_coords.items():
                    if nombre_key in clave or clave in nombre_key:
                        coords = valor
                        break

            if coords_anterior is None or coords is None:
                actividad.distancia_desde_anterior_km = 0.0
            else:
                distancia = calcular_distancia_haversine(
                    coords_anterior[0], coords_anterior[1],
                    coords[0],         coords[1],
                )
                actividad.distancia_desde_anterior_km = round(distancia, 3)

            if coords is not None:
                coords_anterior = coords

    return itinerario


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
    logger.info("[ItineraryAgent] Recuperando contexto multi-tipo de ChromaDB...")
    contexto_texto, textos_chunks = _construir_contexto_completo(
        query = mensaje_usuario,
        lat   = lat_ref,
        lon   = lon_ref,
    )

    # -- 4. Construir el mapa de coordenadas para distancias post-generación -
    mapa_coords = _construir_mapa_coordenadas()
    logger.info(
        "[ItineraryAgent] Mapa de coordenadas cargado: %d entidades.", len(mapa_coords)
    )

    # -- 5. Instanciar el LLM con salida estructurada -----------------------
    # Temperature=0.1 maximiza la adherencia al esquema Pydantic y al contexto,
    # reduciendo al mínimo la probabilidad de alucinaciones o nombres inventados.
    llm = ChatOpenAI(
        model      = _MODEL_CHAT,
        base_url   = os.getenv("URL_ALEMANIA"),
        api_key    = os.getenv("TOKEN"),
        temperature= 0.1,
        max_tokens = 3500,
        timeout    = 120,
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
    # Intento 1: with_structured_output (Pydantic) — más fiable si el LLM
    # lo soporta correctamente.
    # Intento 2 (fallback): petición de JSON en texto plano + parseo manual.
    # Esto resuelve el error sistemático de Apertus-8B con esquemas complejos.
    itinerario_generado: ItinerarioEstructurado | None = None

    # --- Intento 1: structured output ---
    try:
        planificador = llm.with_structured_output(ItinerarioEstructurado)
        itinerario_generado = planificador.invoke(mensajes_para_llm)
        logger.info(
            "[ItineraryAgent] Itinerario generado (intento 1): %d día(s).",
            len(itinerario_generado.dias),
        )
    except Exception as exc_1:
        logger.warning(
            "[ItineraryAgent] with_structured_output falló: %s. "
            "Intentando parseo manual de JSON...", exc_1
        )

    # --- Intento 2: JSON en texto plano + validación Pydantic manual ---
    if itinerario_generado is None:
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
                "[ItineraryAgent] Itinerario generado (intento 2 / parseo manual): %d día(s).",
                len(itinerario_generado.dias),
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
                "itinerario_actual":   itinerario_previo,
                "contexto_recuperado": textos_chunks,
                "messages":            [mensaje_error],
            }

    # -- 8. Post-procesado: calcular distancias reales entre paradas --------
    itinerario_con_distancias = _calcular_distancias_inter_paradas(
        itinerario_generado, mapa_coords
    )

    # -- 9. Convertir el modelo Pydantic a dict estándar --------------------
    itinerario_dict = _itinerario_a_dict(itinerario_con_distancias)

    # -- 10. Construir mensaje informativo para el turista ------------------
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

    # -- 11. Devolver únicamente los campos modificados del estado ----------
    return {
        "itinerario_actual":   itinerario_dict,
        "contexto_recuperado": textos_chunks,
        "messages":            [AIMessage(content=contenido_aviso)],
    }
