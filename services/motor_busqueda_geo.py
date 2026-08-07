"""
services/motor_busqueda_geo.py
===============================
Motor de recuperación semántica y geográfica sobre ChromaDB.

PATRÓN SINGLETON DEL CLIENTE CHROMADB
--------------------------------------
El cliente ChromaDB y la colección se crean UNA SOLA VEZ cuando el módulo
se importa por primera vez y se reutilizan en todas las llamadas posteriores.

Esto es fundamental por dos razones técnicas de ChromaDB 0.4.x:
  1. HNSW en memoria: el índice vectorial vive en RAM. Si el proceso de
     indexación (embeddings.py) no lo persiste correctamente a disco (bug
     conocido en 0.4.14 cuando sync_threshold > nº de elementos), el índice
     solo existe mientras el proceso que lo creó está vivo.
  2. Startup cost: crear un nuevo PersistentClient abre la BD SQLite y
     carga el HNSW desde disco o lo reconstruye desde la cola. Con un
     singleton, esto ocurre una sola vez al arrancar la app.

Al mantener el cliente vivo durante toda la sesión de Streamlit, el índice
HNSW permanece en memoria y todas las búsquedas son instantáneas.
"""

import logging
import os
import re
import sqlite3
import unicodedata

import chromadb
from dotenv import load_dotenv
from openai import OpenAI

from services.geo_utils import calcular_distancia_haversine
from services.limpieza_texto import VERBOS_ENVOLTORIO

load_dotenv()

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuración
# ---------------------------------------------------------------------------

CHROMA_DIR       = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "chroma_db2")
COLLECTION_NAME = "jaen_conocimiento"
MODEL_EMB       = "alias-qwen3-8b-embeddings"

TOP_K_SEMANTICO      = 15    # candidatos semánticos a pedir a Chroma antes de filtrar
DISTANCIA_SIN_COORDS = 999.0 # km asignados cuando el chunk no tiene lat/lon

# Umbral mínimo de similitud semántica (0.0 - 1.0).
# Chroma devuelve distancia coseno (0=idéntico, 2=opuesto).
# Convertimos a similitud con: similitud = max(0.0, 1.0 - distancia).
# Por debajo de este umbral el candidato se descarta antes de llegar al LLM.
# En modo geográfico se suele pasar umbral=0.0 desde el agente llamador.
UMBRAL_SIMILITUD_DEFAULT = 0.35

_CONECTORES = frozenset({
    "de", "del", "la", "el", "los", "las", "un", "una", "y", "en", "al", "a",
})

_COLETILLAS_FINALES = (
    r",?\s*(y|una|uno)\s+de\s+l[oa]s\s+(cosas|lugares|sitios)\s+que\s+(hacer|ver|visitar).*$",
    r",?\s*(una|uno)\s+de\s+l[oa]s\s+.*$",
)


# ---------------------------------------------------------------------------
# SINGLETON: cliente ChromaDB y colección
# ---------------------------------------------------------------------------
# Se inicializan la primera vez que el módulo se importa y se reutilizan.
# Esto garantiza que el índice HNSW (en memoria) siempre esté disponible.

def _asegurar_columna_topic(sqlite_path):
    """Parche de compatibilidad: añade columna 'topic' si no existe."""
    if not os.path.exists(sqlite_path):
        return
    conn = sqlite3.connect(sqlite_path)
    for sql in [
        "ALTER TABLE collections ADD COLUMN topic TEXT NOT NULL DEFAULT ''",
        "ALTER TABLE segments    ADD COLUMN topic TEXT DEFAULT ''",
    ]:
        try:
            conn.execute(sql)
        except sqlite3.OperationalError:
            pass  # columna ya existe
    conn.commit()
    conn.close()


def _crear_cliente_chroma():
    """Crea y devuelve el cliente ChromaDB y la colección (inicio único)."""
    sqlite_path = os.path.join(CHROMA_DIR, "chroma.sqlite3")
    _asegurar_columna_topic(sqlite_path)

    client    = chromadb.PersistentClient(path=CHROMA_DIR)
    coleccion = client.get_collection(name=COLLECTION_NAME)
    logger.info(
        "[Motor] Cliente ChromaDB inicializado. Docs: %d", coleccion.count()
    )
    return client, coleccion


# Inicialización del singleton al importar el módulo
try:
    _chroma_client, _coleccion = _crear_cliente_chroma()
    logger.info("[Motor] Singleton ChromaDB listo.")
except Exception as _e:
    logger.error("[Motor] Error al inicializar ChromaDB: %s", _e)
    _chroma_client = None
    _coleccion     = None


def _get_coleccion():
    """Devuelve la colección singleton. Reintentar si aún no está lista."""
    global _chroma_client, _coleccion
    if _coleccion is None:
        logger.warning("[Motor] Reintentando inicialización de ChromaDB...")
        try:
            _chroma_client, _coleccion = _crear_cliente_chroma()
        except Exception as exc:
            raise RuntimeError(f"No se pudo conectar a ChromaDB: {exc}") from exc
    return _coleccion


# ---------------------------------------------------------------------------
# Embedding
# ---------------------------------------------------------------------------

def get_embedding(texto: str) -> list[float]:
    """Llama a la API de embeddings y devuelve el vector como lista de floats."""
    client = OpenAI(
        base_url=os.getenv("URL_ALEMANIA"),
        api_key=os.getenv("TOKEN"),
    )
    respuesta = client.embeddings.create(model=MODEL_EMB, input=[texto])
    return respuesta.data[0].embedding


# ---------------------------------------------------------------------------
# Construcción del filtro where
# ---------------------------------------------------------------------------

def normalizar_nombre_entidad(nombre: str) -> str:
    """
    Reduce el nombre de una entidad a una clave canónica para deduplicar.

    Las fuentes scrapeadas nombran el mismo sitio de varias formas
    ("Basílica de San Ildefonso", "Admirar la Basílica de San Ildefonso",
    "Iglesia y plaza San Ildefonso"). Sin normalizar, cada variante ocupa un
    hueco distinto del contexto y el planificador acaba repitiendo la parada.

    Se eliminan acentos, verbos envoltorio, artículos iniciales, coletillas
    finales de las guías y todo signo de puntuación.

    Parámetros
    ----------
    nombre : str  Nombre tal cual viene en los metadatos de ChromaDB.

    Retorna
    -------
    str  Clave canónica en minúsculas y sin acentos.
    """
    texto = nombre.lower().strip()

    # Quitar acentos para que "basilica" y "basílica" colapsen.
    texto = "".join(
        c for c in unicodedata.normalize("NFD", texto)
        if unicodedata.category(c) != "Mn"
    )

    # La catedral aparece con muchísimas variantes; se fuerza una sola clave.
    # Coletillas finales del tipo ", una de las cosas que hacer".
    for patron in _COLETILLAS_FINALES:
        texto = re.sub(patron, "", texto)

    # Verbo envoltorio inicial, con el artículo que le siga.
    for verbo in VERBOS_ENVOLTORIO:
        if texto.startswith(verbo + " "):
            texto = texto[len(verbo) + 1:]
            break

    # Artículos iniciales sobrantes ("la basilica" -> "basilica").
    texto = re.sub(r"^(el|la|los|las|un|una|unos|unas)\s+", "", texto)

    # La catedral aparece con muchísimas variantes ("Catedral de Jaén",
    # "La Catedral de la Asunción de Jaén"...) y conviene una clave única.
    # La comprobación es por PRINCIPIO de nombre, no por contenido: con un
    # 'in' se llevaba por delante a cualquier entidad que mencionara la
    # catedral, y el hotel "Apartamentos La Catedral De Jaen" acababa
    # compartiendo clave con el monumento. Se confundían entre sí al
    # deduplicar y al deducir el tipo de parada.
    if texto.startswith("catedral"):
        return "catedral de jaen"

    # Puntuación fuera y espacios colapsados.
    texto = re.sub(r"[^\w\s]", " ", texto)
    texto = re.sub(r"\s+", " ", texto).strip()

    # Palabras de enlace: "parque del seminario" y "parque seminario" son el
    # mismo sitio. Se eliminan siempre, porque nunca distinguen dos entidades.
    tokens = [t for t in texto.split() if t not in _CONECTORES]

    # "Refugio antiaéreo de Jaén" y "Refugio antiaéreo" también lo son. El
    # gentilicio solo se descarta si quedan al menos dos tokens con contenido,
    # para no convertir "Hotel Jaén" en el genérico "hotel".
    if "jaen" in tokens and len([t for t in tokens if t != "jaen"]) >= 2:
        tokens = [t for t in tokens if t != "jaen"]

    return " ".join(tokens)


def construir_mapa_coordenadas() -> dict[str, tuple[float, float]]:
    """
    Devuelve un diccionario {nombre_entidad normalizado → (lat, lon)}.

    Lo usan el planificador y el validador para calcular las distancias reales
    entre paradas consecutivas. Vive aquí, y no en un agente, porque consulta
    la colección de ChromaDB y ambos nodos del grafo lo necesitan.

    Reutiliza la colección singleton en lugar de abrir un segundo
    PersistentClient: en Chroma 0.4.x el índice HNSW vive en memoria y
    duplicar el cliente es desaconsejable.

    Retorna
    -------
    dict[str, tuple[float, float]]
        Mapa de nombres canónicos a coordenadas. Vacío si la consulta falla.
    """
    try:
        coleccion  = _get_coleccion()
        resultados = coleccion.get(include=["metadatas"])

        mapa: dict[str, tuple[float, float]] = {}
        for meta in resultados.get("metadatas", []):
            nombre = meta.get("nombre_entidad", "")
            lat    = meta.get("latitud")
            lon    = meta.get("longitud")
            if nombre and lat is not None and lon is not None:
                mapa[normalizar_nombre_entidad(nombre)] = (float(lat), float(lon))
        return mapa

    except Exception as exc:
        logger.warning("[Motor] No se pudo construir el mapa de coordenadas: %s", exc)
        return {}


# Duraciones admisibles para una visita, en minutos. El tope inferior descarta
# los dos valores basura del scraper ("3 -  31d", "7 -  30d", que son días de
# un seguro de viaje y de una tarjeta eSIM de Civitatis).
_MIN_DURACION_VISITA = 10
_MAX_DURACION_VISITA = 240

# Formas en que las guías escriben la duración, de la más específica a la más
# general: "1h 30m" tiene que probarse antes que "1 hora", o esta última
# capturaría solo la primera cifra.
_PATRONES_DURACION: tuple[tuple[re.Pattern, "callable"], ...] = (
    (re.compile(r"(\d+)\s*h\s*(\d+)\s*m"),      lambda c: int(c.group(1)) * 60 + int(c.group(2))),
    (re.compile(r"(\d+)\s*horas?\s*y\s*media"), lambda c: int(c.group(1)) * 60 + 30),
    (re.compile(r"(\d+)\s*horas?"),             lambda c: int(c.group(1)) * 60),
    (re.compile(r"(\d+)\s*minutos?"),           lambda c: int(c.group(1))),
    (re.compile(r"(\d+)\s*h\b"),                lambda c: int(c.group(1)) * 60),
)

_PATRON_CAMPO_DURACION = re.compile(
    r"Duraci[oó]n de la visita\s*:\s*([^.\n]+)", re.I
)


def _duracion_a_minutos(texto: str) -> int | None:
    """
    Interpreta el valor del campo "Duración de la visita" en minutos.

    Las fuentes lo escriben de formas distintas ("30 minutos", "1 hora y
    media", "1h 30m", "2 horas") y a veces como rango ("1h 30m - 2h"). En los
    rangos se toma el EXTREMO SUPERIOR: si la visita se alarga respecto a lo
    planificado el resto del día se desmonta, mientras que si se acorta solo
    sobra tiempo.

    Parámetros
    ----------
    texto : str  Valor del campo tal como aparece en el chunk.

    Retorna
    -------
    int | None  Minutos, o None si no se puede interpretar o es absurdo.
    """
    limpio = (texto or "").lower().strip()

    # "3 -  31d": el scraper coló ahí la vigencia en días de dos productos de
    # Civitatis que no son visitas.
    if re.search(r"\d\s*d\b", limpio):
        return None

    valores: list[int] = []
    for parte in re.split(r"\s*-\s*", limpio):
        for patron, convertir in _PATRONES_DURACION:
            coincidencia = patron.search(parte)
            if coincidencia:
                valores.append(convertir(coincidencia))
                break

    if not valores:
        return None

    minutos = max(valores)
    if not _MIN_DURACION_VISITA <= minutos <= _MAX_DURACION_VISITA:
        return None
    return minutos


def construir_mapa_duraciones() -> dict[str, int]:
    """
    Devuelve un diccionario {nombre_entidad normalizado → minutos de visita}.

    La duración viene en el propio texto indexado, en un chunk dedicado del
    tipo "Lugar: Catedral de la Asunción. Duracion de la visita: 1 hora y
    media", así que no hace falta reindexar nada para aprovecharla.

    Se construye igual que 'construir_mapa_coordenadas' y por el mismo motivo:
    lo necesita el validador para dar a cada parada el tiempo que de verdad
    lleva, en lugar de la hora y media fija que se aplicaba a todas. Medido
    sobre las 35 entidades interpretables, esa constante se desviaba de la
    duración real en 39 minutos de media.

    Retorna
    -------
    dict[str, int]  Mapa de nombres canónicos a minutos. Vacío si falla.
    """
    try:
        coleccion  = _get_coleccion()
        resultados = coleccion.get(include=["documents", "metadatas"])

        mapa: dict[str, int] = {}
        for documento, meta in zip(
            resultados.get("documents", []), resultados.get("metadatas", [])
        ):
            nombre = meta.get("nombre_entidad", "")
            if not nombre:
                continue

            coincidencia = _PATRON_CAMPO_DURACION.search(documento or "")
            if not coincidencia:
                continue

            minutos = _duracion_a_minutos(coincidencia.group(1))
            if minutos is not None:
                mapa.setdefault(normalizar_nombre_entidad(nombre), minutos)

        logger.info("[Motor] Duraciones de visita recuperadas: %d", len(mapa))
        return mapa

    except Exception as exc:
        logger.warning("[Motor] No se pudo construir el mapa de duraciones: %s", exc)
        return {}


def buscar_coordenadas(
    nombre: str,
    mapa: dict[str, tuple[float, float]],
) -> tuple[float, float] | None:
    """
    Localiza las coordenadas de una entidad en el mapa, tolerando variantes.

    Primero prueba la clave canónica exacta y, si falla, acepta que un nombre
    esté contenido en el otro ("basilica san ildefonso" dentro de
    "iglesia plaza basilica san ildefonso").

    Parámetros
    ----------
    nombre : str   Nombre de la entidad tal como aparece en el itinerario.
    mapa   : dict  Mapa devuelto por 'construir_mapa_coordenadas'.

    Retorna
    -------
    tuple[float, float] | None  Coordenadas, o None si no se encuentra.
    """
    clave = normalizar_nombre_entidad(nombre)
    if not clave:
        return None

    if clave in mapa:
        return mapa[clave]

    for clave_mapa, coords in mapa.items():
        if clave in clave_mapa or clave_mapa in clave:
            return coords

    return None


def _construir_where(tipo_entidad: str, filtro_metadata: dict | None) -> dict:
    """
    Construye la cláusula 'where' de Chroma.
    Para un solo filtro usa la forma simple {campo: valor} (más compatible
    con distintas versiones de ChromaDB).
    """
    if not filtro_metadata:
        # Forma simple: más compatible con ChromaDB 0.4.x
        return {"tipo": tipo_entidad}

    # Varios filtros: combinar con $and
    condiciones = [{"tipo": tipo_entidad}]
    for campo, valor in filtro_metadata.items():
        condiciones.append({campo: valor})
    return {"$and": condiciones}


# ---------------------------------------------------------------------------
# Función principal de búsqueda
# ---------------------------------------------------------------------------

def buscar_por_cercania(
    query_texto: str,
    lat_origen: float,
    lon_origen: float,
    tipo_entidad: str,
    top_n: int,
    modo: str = "geografico",
    umbral_similitud: float = UMBRAL_SIMILITUD_DEFAULT,
    filtro_metadata: dict | None = None,
    top_k_candidatos: int | None = None,
) -> list[dict]:
    """
    Recupera candidatos de ChromaDB filtrados por relevancia semántica y,
    según el modo, ordenados por cercanía geográfica o por relevancia pura.

    Parámetros
    ----------
    query_texto      : str    Texto de la consulta del usuario.
    lat_origen       : float  Latitud del punto de referencia.
    lon_origen       : float  Longitud del punto de referencia.
    tipo_entidad     : str    "lugar", "restaurante" u "hotel".
    top_n            : int    Número máximo de resultados a devolver.
    modo             : str
        "geografico" (por defecto): entre los resultados relevantes ordena
            por distancia física. Usar para recomendaciones de proximidad.
        "semantico": ordena por relevancia semántica, ignora distancia.
            Usar para preguntas culturales donde la cercanía no importa.
    umbral_similitud : float  Similitud coseno mínima (0-1).
        En modo geográfico pasar 0.0 para no descartar ningún candidato.
        En modo semántico mantener el valor por defecto (0.35) para evitar
        que chunks poco relevantes lleguen al LLM y provoquen alucinaciones.
    filtro_metadata  : dict | None  Filtros adicionales de metadatos.
    top_k_candidatos : int | None
        Tamaño del pool de chunks que se pide a ChromaDB ANTES de deduplicar
        por entidad. Si es None se usa TOP_K_SEMANTICO.

        Es el parámetro que limita de verdad la variedad del resultado: la
        base tiene varios chunks por entidad, así que un pool pequeño colapsa
        a muy pocas entidades únicas tras la deduplicación (con 15 chunks de
        tipo 'lugar' salen ~12 entidades, de las cuales solo 2 tienen
        coordenadas). Los agentes que necesitan muchas entidades distintas
        —el planificador de itinerarios— deben subirlo explícitamente.

    Retorna
    -------
    list[dict]  Candidatos con 'nombre', 'distancia_km', 'similitud', 'texto'.
    """
    coleccion = _get_coleccion()

    # 1. Obtener embedding de la consulta
    embedding = get_embedding(query_texto)

    # 2. Consultar ChromaDB
    resultados = coleccion.query(
        query_embeddings = [embedding],
        n_results        = top_k_candidatos or TOP_K_SEMANTICO,
        where            = _construir_where(tipo_entidad, filtro_metadata),
        include          = ["documents", "metadatas", "distances"],
    )

    documentos            = resultados["documents"][0]
    metadatos             = resultados["metadatas"][0]
    distancias_semanticas = resultados["distances"][0]

    # 3. Deduplicar, filtrar por umbral y calcular distancia física
    candidatos: list[dict] = []
    vistos: set[str] = set()

    for documento, meta, dist_semantica in zip(documentos, metadatos, distancias_semanticas):
        nombre_original = meta.get("nombre_entidad", "Desconocido")
        nombre_limpio   = normalizar_nombre_entidad(nombre_original)

        if nombre_limpio in vistos:
            continue
        vistos.add(nombre_limpio)

        # Similitud coseno normalizada: 0=opuesto, 1=idéntico
        similitud = max(0.0, 1.0 - dist_semantica)

        if similitud < umbral_similitud:
            continue  # descartar candidato poco relevante

        # Distancia física
        lat = meta.get("latitud")
        lon = meta.get("longitud")
        if lat is not None and lon is not None:
            distancia_km = calcular_distancia_haversine(lat_origen, lon_origen, lat, lon)
        else:
            distancia_km = DISTANCIA_SIN_COORDS

        candidatos.append({
            "nombre":       nombre_original,
            "distancia_km": round(distancia_km, 3),
            "similitud":    round(similitud, 3),
            "texto":        documento,
            # Las coordenadas viajan con el candidato porque quien lo presenta
            # necesita algo más que la distancia: un tramo de 550 metros es un
            # paseo en el casco histórico y una bajada de 200 metros de
            # desnivel si sale del cerro de Santa Catalina.
            "lat":          float(lat) if lat is not None else None,
            "lon":          float(lon) if lon is not None else None,
        })

    # 4. Ordenar según el modo
    if modo == "semantico":
        pass  # ChromaDB ya devuelve en orden de relevancia semántica
    else:
        candidatos.sort(key=lambda x: x["distancia_km"])

    return candidatos[:top_n]