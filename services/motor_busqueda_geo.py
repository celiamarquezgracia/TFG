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
import sqlite3

import chromadb
from dotenv import load_dotenv
from openai import OpenAI

from services.geo_utils import calcular_distancia_haversine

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
        n_results        = TOP_K_SEMANTICO,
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

        # Normalización del nombre para deduplicar
        nombre_limpio = nombre_original.lower()
        for prefijo in ["visitar ", "admirar ", "almorzar en ", "cenar en "]:
            if nombre_limpio.startswith(prefijo):
                nombre_limpio = nombre_limpio[len(prefijo):]
        if "catedral" in nombre_limpio:
            nombre_limpio = "catedral de jaen"
        nombre_limpio = nombre_limpio.strip()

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
        })

    # 4. Ordenar según el modo
    if modo == "semantico":
        pass  # ChromaDB ya devuelve en orden de relevancia semántica
    else:
        candidatos.sort(key=lambda x: x["distancia_km"])

    return candidatos[:top_n]