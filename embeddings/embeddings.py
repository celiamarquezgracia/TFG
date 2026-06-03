"""
embeddings2.py
==============
Crea una base de datos vectorial ChromaDB indexando los chunks de
base_conocimiento_chunks.json.

Reglas de procesamiento:
- Los chunks cuyo contenido contiene "Coordenadas:" NO se indexan como documentos.
  En su lugar, la latitud y longitud se añaden como metadatos a todos los chunks
  del mismo "Lugar:" o "Restaurante:".
- Para restaurantes, el campo Coordenadas está incrustado en el chunk de Dirección,
  por lo que dicho chunk se limpia (se elimina la parte de Coordenadas) antes de
  indexarlo, y las coordenadas se propagan como metadatos al grupo.
"""

import json
import os
import re
import time

import chromadb
from chromadb.utils import embedding_functions
from dotenv import load_dotenv
from openai import OpenAI

# ---------------------------------------------------------------------------
# Configuración
# ---------------------------------------------------------------------------
load_dotenv()

URL   = os.getenv("URL_ALEMANIA")
TOKEN = os.getenv("TOKEN")
MODEL_EMB = "alias-qwen3-8b-embeddings"

CHUNKS_FILE   = "base_conocimiento_chunks.json"
CHROMA_DIR    = "./chroma_db2"
COLLECTION_NAME = "jaen_conocimiento"

# Pausa entre llamadas al servidor de embeddings (segundos)
SLEEP_BETWEEN_CALLS = 0.1
# Número de chunks por lote
BATCH_SIZE = 32

# ---------------------------------------------------------------------------
# Cliente de embeddings (servidor alemán via OpenAI-compatible API)
# ---------------------------------------------------------------------------
client_emb = OpenAI(
    base_url=URL,
    api_key=TOKEN,
)


def get_embeddings(texts: list[str]) -> list[list[float]]:
    """Llama al servidor alemán para obtener embeddings de una lista de textos."""
    response = client_emb.embeddings.create(
        model=MODEL_EMB,
        input=texts,
    )
    # Ordenar por índice por si la API no devuelve en orden
    embeddings = [item.embedding for item in sorted(response.data, key=lambda x: x.index)]
    return embeddings


# ---------------------------------------------------------------------------
# Utilidades de parseo
# ---------------------------------------------------------------------------

# Regex para extraer latitud y longitud desde el texto de coordenadas
COORD_PATTERN = re.compile(
    r"[Cc]oordenadas:\s*\{['\"]?latitud['\"]?\s*:\s*([^\s,}]+),\s*['\"]?longitud['\"]?\s*:\s*([^\s}]+)\}"
)


def parse_coordenadas(texto: str) -> tuple[float | None, float | None]:
    """Extrae (latitud, longitud) del texto. Devuelve (None, None) si no hay coords válidas."""
    match = COORD_PATTERN.search(texto)
    if not match:
        return None, None
    try:
        lat_str = match.group(1).strip().rstrip("'\"")
        lon_str = match.group(2).strip().rstrip("'\"}")
        lat = float(lat_str) if lat_str.lower() != "none" else None
        lon = float(lon_str) if lon_str.lower() != "none" else None
        return lat, lon
    except (ValueError, AttributeError):
        return None, None


def strip_coordenadas(texto: str) -> str:
    """Elimina la parte 'Coordenadas: {...}' del texto de un chunk."""
    # Elimina desde '. Coordenadas:' o ' Coordenadas:' hasta el final del bloque
    cleaned = re.sub(
        r"\.?\s*[Cc]oordenadas:\s*\{[^}]+\}",
        "",
        texto,
    ).strip()
    return cleaned


def get_entity_prefix(contenido: str) -> str | None:
    """
    Devuelve el prefijo de entidad (p.ej. 'Lugar: Catedral de la Asunción',
    'Hotel: Hotel Condestable Iranzo' o 'Restaurante: El Balcón') que identifica
    el grupo al que pertenece el chunk. Devuelve None si no se puede determinar.
    """
    match = re.match(r"^((?:Lugar|Hotel|Restaurante):\s*[^.]+)", contenido)
    if match:
        return match.group(1).strip()
    return None


def es_chunk_coordenadas_standalone(contenido: str) -> bool:
    """
    Devuelve True si el chunk es exclusivamente un registro de coordenadas
    (p.ej. "Lugar: X. Coordenadas: {...}" o "Hotel: X. Coordenadas: {...}")
    que debe omitirse como documento.

    Los restaurantes mezclan dirección + coordenadas en un mismo chunk,
    por lo que esos NO son standalone — se limpian y se indexan.
    """
    if re.match(r"^(?:Lugar|Hotel):\s*[^.]+\.\s*[Cc]oordenadas:\s*\{", contenido):
        return True
    return False


def es_chunk_restaurante_con_coordenadas(contenido: str) -> bool:
    """True si es el chunk de dirección de un restaurante, que incluye coordenadas."""
    return contenido.startswith("Restaurante:") and "Coordenadas:" in contenido


# ---------------------------------------------------------------------------
# Paso 1 – Construir mapa de coordenadas por entidad
# ---------------------------------------------------------------------------

def construir_mapa_coordenadas(chunks: list[dict]) -> dict[str, tuple[float | None, float | None]]:
    """
    Recorre todos los chunks y construye un dict:
        prefijo_entidad -> (latitud, longitud)

    Para lugares: usa los chunks standalone de coordenadas.
    Para restaurantes: extrae las coords del chunk de dirección.
    """
    mapa: dict[str, tuple[float | None, float | None]] = {}

    for chunk in chunks:
        contenido = chunk["contenido"]

        if es_chunk_coordenadas_standalone(contenido):
            prefijo = get_entity_prefix(contenido)
            if prefijo:
                lat, lon = parse_coordenadas(contenido)
                mapa[prefijo] = (lat, lon)

        elif es_chunk_restaurante_con_coordenadas(contenido):
            prefijo = get_entity_prefix(contenido)
            if prefijo:
                lat, lon = parse_coordenadas(contenido)
                mapa[prefijo] = (lat, lon)

    return mapa


# ---------------------------------------------------------------------------
# Paso 2 – Filtrar y preparar chunks para indexación
# ---------------------------------------------------------------------------

def preparar_chunks(
    chunks: list[dict],
    mapa_coords: dict[str, tuple[float | None, float | None]],
) -> list[dict]:
    """
    Devuelve la lista de chunks listos para indexar con sus metadatos.
    Cada elemento tiene: id, documento, metadatos.

    - Se omiten los chunks standalone de coordenadas.
    - Los chunks de restaurante con coordenadas se limpian (se quita la parte coords).
    - Se añaden latitud/longitud como metadatos cuando estén disponibles.
    """
    resultado = []

    for chunk in chunks:
        chunk_id  = str(chunk["id"])
        contenido = chunk["contenido"]

        # --- Omitir chunks standalone de coordenadas (Lugar) ---
        if es_chunk_coordenadas_standalone(contenido):
            continue

        # --- Limpiar chunk de restaurante con coordenadas ---
        if es_chunk_restaurante_con_coordenadas(contenido):
            documento = strip_coordenadas(contenido)
        else:
            documento = contenido

        # --- Construir metadatos ---
        metadatos: dict = {"chunk_id": chunk["id"]}

        prefijo = get_entity_prefix(contenido)
        if prefijo and prefijo in mapa_coords:
            lat, lon = mapa_coords[prefijo]
            if lat is not None:
                metadatos["latitud"]  = lat
                metadatos["longitud"] = lon

        # Añadir tipo de entidad como metadato extra
        if contenido.startswith("Restaurante:"):
            metadatos["tipo"] = "restaurante"
            nombre = re.match(r"^Restaurante:\s*([^.]+)", contenido)
            if nombre:
                metadatos["nombre_entidad"] = nombre.group(1).strip()
        elif contenido.startswith("Hotel:"):
            metadatos["tipo"] = "hotel"
            nombre = re.match(r"^Hotel:\s*([^.]+)", contenido)
            if nombre:
                metadatos["nombre_entidad"] = nombre.group(1).strip()
        elif contenido.startswith("Lugar:"):
            metadatos["tipo"] = "lugar"
            nombre = re.match(r"^Lugar:\s*([^.]+)", contenido)
            if nombre:
                metadatos["nombre_entidad"] = nombre.group(1).strip()

        resultado.append({
            "id":        chunk_id,
            "documento": documento,
            "metadatos": metadatos,
        })

    return resultado


# ---------------------------------------------------------------------------
# Paso 3 – Indexar en ChromaDB
# ---------------------------------------------------------------------------

def indexar_en_chroma(chunks_preparados: list[dict]) -> None:
    """Genera embeddings en lotes e inserta en ChromaDB."""

    # Inicializar ChromaDB persistente
    chroma_client = chromadb.PersistentClient(path=CHROMA_DIR)

    # Eliminar colección si ya existe para empezar desde cero
    existing = [c.name for c in chroma_client.list_collections()]
    if COLLECTION_NAME in existing:
        print(f"[INFO] Eliminando colección existente '{COLLECTION_NAME}'...")
        chroma_client.delete_collection(COLLECTION_NAME)

    collection = chroma_client.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    total = len(chunks_preparados)
    print(f"[INFO] Indexando {total} chunks en '{COLLECTION_NAME}'...")

    for inicio in range(0, total, BATCH_SIZE):
        lote = chunks_preparados[inicio : inicio + BATCH_SIZE]
        textos    = [c["documento"] for c in lote]
        ids       = [c["id"]        for c in lote]
        metadatos = [c["metadatos"] for c in lote]

        print(f"  → Lote {inicio // BATCH_SIZE + 1}: chunks {inicio + 1}–{min(inicio + BATCH_SIZE, total)}", end="", flush=True)

        embeddings = get_embeddings(textos)

        collection.add(
            ids        = ids,
            documents  = textos,
            embeddings = embeddings,
            metadatas  = metadatos,
        )

        print(f"  ✓")
        time.sleep(SLEEP_BETWEEN_CALLS)

    print(f"\n[OK] Indexación completa. Total documentos en colección: {collection.count()}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    # Cargar chunks
    print(f"[INFO] Cargando chunks desde '{CHUNKS_FILE}'...")
    with open(CHUNKS_FILE, encoding="utf-8") as f:
        chunks = json.load(f)
    print(f"[INFO] Total chunks en archivo: {len(chunks)}")

    # Construir mapa de coordenadas
    mapa_coords = construir_mapa_coordenadas(chunks)
    print(f"[INFO] Entidades con coordenadas encontradas: {len(mapa_coords)}")

    # Preparar chunks (filtrar coords standalone, limpiar restaurantes, añadir metadatos)
    chunks_preparados = preparar_chunks(chunks, mapa_coords)
    print(f"[INFO] Chunks a indexar (tras filtrado): {len(chunks_preparados)}")
    print(f"[INFO] Chunks omitidos (coordenadas standalone): {len(chunks) - len(chunks_preparados)}")

    # Indexar
    indexar_en_chroma(chunks_preparados)


if __name__ == "__main__":
    main()
