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
`temperature` y `timeout` siguen en cada agente, y `max_tokens` también salvo
en el planificador. No son un detalle de infraestructura: están medidos uno a
uno contra su propio prompt, y sacarlos de su sitio dejaría el número lejos de
la medición que lo justifica.

La excepción es el tope de salida del planificador, que sí vive aquí porque
depende del modelo y no solo del prompt: ver `tope_planificador`.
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
# Tope de salida del planificador
# ---------------------------------------------------------------------------
# Es el único parámetro de generación que no puede vivir en su agente, porque
# no depende solo del prompt: cada modelo necesita uno distinto, y por motivos
# opuestos. Medido con el prompt real del planificador (~8.600 caracteres),
# tres peticiones por valor:
#
#     max_tokens     Apertus-8B     GPT-OSS-120b
#         1500          3/3              —
#         2500          3/3            2/3
#         4000          1/3            3/3
#         6000          0/3            3/3
#         8000           —             3/3
#
# Los dos fallan, pero no por lo mismo. A Apertus el despliegue le rechaza la
# petición de ENTRADA cuando el tope es alto: contesta con un error en 0,1-0,3 s
# que el proxy disfraza de "502 Proxy Error" y parece una caída de
# infraestructura. Al modelo grande no le rechazan nada: es que no le cabe la
# respuesta, se corta a medias y el JSON no se puede leer. Por eso a uno hay
# que bajarle el número y al otro subírselo.
#
# Quien añada un modelo tiene que medirlo; sin entrada en la tabla se usa el
# valor conservador, que es el que funciona con el modelo pequeño.
#
# Subir de 4000 con el modelo grande NO arregla el plan de cuatro días, que es
# el más largo del conjunto de evaluación: con 4000, 8000 y 12000 falla más o
# menos una vez de cada tres, y ampliar el plazo de espera de 60 s a 150 s
# tampoco lo cambia (2/3 en los dos casos). Lo que devuelve en esos fallos es
# una respuesta VACÍA, no un JSON cortado, así que no es cuestión de sitio ni
# de tiempo: es el modelo. Apertus-8B, con el mismo prompt, entregó plan en
# las diez peticiones del conjunto.

TOPE_PLANIFICADOR_POR_DEFECTO: int = 2500

_TOPES_PLANIFICADOR: dict[str, int] = {
    MODELO_CHAT_POR_DEFECTO: 2500,
    "01 - GPT-OSS-120b - an open model released by OpenAI in August 2025": 4000,
}


def tope_planificador() -> int:
    """
    Devuelve el `max_tokens` medido para el modelo en uso en el planificador.

    Retorna
    -------
    int
        El valor de la tabla, o `TOPE_PLANIFICADOR_POR_DEFECTO` si el modelo
        no está medido.
    """
    return _TOPES_PLANIFICADOR.get(_modelo_chat, TOPE_PLANIFICADOR_POR_DEFECTO)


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
