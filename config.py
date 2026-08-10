"""
config.py
=========
Configuración compartida del modelo de lenguaje y de su endpoint.

POR QUÉ EXISTE ESTE MÓDULO
---------------------------
El identificador del modelo de chat estaba escrito a mano en los cuatro
agentes (`conversational_agent`, `knowledge_agent`, `geo_agent` e
`itinerary_agent`), junto con el mismo bloque de `base_url` y `api_key` leídos
del entorno. Cambiar de modelo obligaba a tocar cuatro ficheros y a acordarse
de los seis sitios donde se instancia `ChatOpenAI`.

La evaluación necesita justo lo contrario: ejecutar el sistema entero contra
dos modelos distintos y comparar los resultados, sin editar código entre una
tanda y la siguiente. De ahí las dos formas de fijar el modelo que ofrece este
módulo:

  - la variable de entorno `MODELO_CHAT`, que se lee al importar y sirve para
    lanzar la aplicación completa contra otro modelo:

        MODELO_CHAT="alias-gpt-oss-120b" ./.venv310/bin/streamlit run app.py

  - `usar_modelo_chat()`, que lo cambia en caliente dentro de un mismo proceso.
    Es la que usan los guiones de evaluación para recorrer varios modelos sin
    volver a levantar ChromaDB, que tarda en arrancar porque el índice HNSW se
    carga en memoria.

Los agentes leen el modelo en el momento de instanciar el LLM, no al
importarse, así que el cambio en caliente les llega sin recargar módulos.

QUÉ NO CENTRALIZA
------------------
`max_tokens`, `temperature` y `timeout` siguen en cada agente. No son un
detalle de infraestructura: están medidos uno a uno contra su propio prompt
—el planificador se cae por encima de 2500, y el porqué está escrito allí— y
sacarlos de su sitio dejaría el número lejos de la medición que lo justifica.
Además habría que remedirlos con cada modelo nuevo.
"""

import logging
import os

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

load_dotenv()

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Modelo de chat
# ---------------------------------------------------------------------------

# El nombre largo ES el identificador del modelo en el servidor alemán
# (Blablador de Jülich); no es una descripción que se pueda recortar.
MODELO_CHAT_POR_DEFECTO: str = (
    "15 - Apertus-8B-Instruct-2509 - A new swiss model from September 2025"
)

# Modelo en uso. Arranca con lo que diga la variable de entorno `MODELO_CHAT`
# y, si no está definida, con el de siempre: la aplicación se comporta igual
# que antes de existir este módulo mientras nadie pida lo contrario.
_modelo_chat: str = os.getenv("MODELO_CHAT") or MODELO_CHAT_POR_DEFECTO


def modelo_chat() -> str:
    """
    Devuelve el identificador del modelo de chat en uso.

    Retorna
    -------
    str
        Identificador tal y como lo espera el endpoint OpenAI-compatible.
    """
    return _modelo_chat


def usar_modelo_chat(nombre: str) -> str:
    """
    Cambia el modelo de chat para el resto del proceso.

    Pensada para los guiones de evaluación, que recorren varios modelos en una
    sola ejecución. Los agentes consultan el modelo cada vez que instancian el
    LLM, así que el cambio surte efecto en el turno siguiente.

    Parámetros
    ----------
    nombre : str
        Identificador del modelo en el servidor.

    Retorna
    -------
    str
        El modelo que quedaba fijado antes de la llamada, por si hay que
        restaurarlo al terminar.
    """
    global _modelo_chat

    anterior    = _modelo_chat
    _modelo_chat = nombre
    logger.info("[Config] Modelo de chat: '%s' -> '%s'", anterior, nombre)
    return anterior


# ---------------------------------------------------------------------------
# Fábrica de clientes
# ---------------------------------------------------------------------------

def crear_llm_chat(
    temperature: float,
    max_tokens: int,
    timeout: int = 120,
    max_retries: int = 0,
    **extra,
) -> ChatOpenAI:
    """
    Instancia un cliente de chat contra el servidor de modelos.

    Rellena el modelo y las credenciales; el resto de parámetros los pone quien
    llama, porque están medidos contra su propio prompt.

    `max_retries` vale 0 por defecto a propósito. Los reintentos internos de
    `ChatOpenAI` se multiplican con los que ya hacen los agentes por su cuenta
    (3 intentos propios x 3 llamadas internas = 9 peticiones), y con el
    servidor caído eso convirtió un turno del planificador en 435 segundos de
    espera. Quien necesite reintentar, que lo haga en su bucle y sepa cuántos
    hace.

    Parámetros
    ----------
    temperature : float
        Temperatura de muestreo.
    max_tokens : int
        Tope de tokens de salida. Ojo: el despliegue rechaza la petición de
        ENTRADA cuando este número es demasiado alto y devuelve un 502 del
        proxy que parece una caída del servidor. Ver la medición en
        `itinerary_agent`.
    timeout : int, opcional
        Segundos de espera antes de abandonar la petición.
    max_retries : int, opcional
        Reintentos internos del cliente.
    **extra
        Cualquier otro parámetro de `ChatOpenAI`.

    Retorna
    -------
    ChatOpenAI
        Cliente listo para invocar.
    """
    return ChatOpenAI(
        model       = _modelo_chat,
        base_url    = os.getenv("URL_ALEMANIA"),
        api_key     = os.getenv("TOKEN"),
        temperature = temperature,
        max_tokens  = max_tokens,
        timeout     = timeout,
        max_retries = max_retries,
        **extra,
    )
