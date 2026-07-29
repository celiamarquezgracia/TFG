import json
import os
import re
import time

import chromadb
from dotenv import load_dotenv
from openai import OpenAI


load_dotenv()

URL   = os.getenv("URL_ALEMANIA")
TOKEN = os.getenv("TOKEN")
MODEL_EMB = "alias-qwen3-8b-embeddings"

CHUNKS_FILE   = "JSON/base_conocimiento_chunks.json"
CHROMA_DIR    = "./chroma_db2"
COLLECTION_NAME = "jaen_conocimiento"

SLEEP_BETWEEN_CALLS = 0.1
BATCH_SIZE = 32

client_emb = OpenAI(
    base_url=URL,
    api_key=TOKEN,
)


def get_embeddings(texts):
    response = client_emb.embeddings.create(
        model=MODEL_EMB,
        input=texts,
    )
    embeddings = [item.embedding for item in sorted(response.data, key=lambda x: x.index)]
    return embeddings


COORD_PATTERN = re.compile(
    r"[Cc]oordenadas:\s*\{['\"]?latitud['\"]?\s*:\s*([^\s,}]+),\s*['\"]?longitud['\"]?\s*:\s*([^\s}]+)\}"
)


def parse_coordenadas(texto):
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


def strip_coordenadas(texto):
    cleaned = re.sub(
        r"\.?\s*[Cc]oordenadas:\s*\{[^}]+\}",
        "",
        texto,
    ).strip()
    return cleaned


def get_entity_prefix(contenido):
    match = re.match(r"^((?:Lugar|Hotel|Restaurante):\s*[^.]+)", contenido)
    if match:
        return match.group(1).strip()
    return None


def es_chunk_coordenadas(contenido):
    if re.match(r"^(?:Lugar|Hotel):\s*[^.]+\.\s*[Cc]oordenadas:\s*\{", contenido):
        return True
    return False


def es_chunk_restaurante_con_coordenadas(contenido):
    return contenido.startswith("Restaurante:") and "Coordenadas:" in contenido


def construir_mapa_coordenadas(chunks): # Diccionario de ubicaciones con sus repectivas coordenadas
    mapa: dict[str, tuple[float | None, float | None]] = {}

    for chunk in chunks:
        contenido = chunk["contenido"]

        if es_chunk_coordenadas(contenido):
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


def preparar_chunks(chunks, mapa_coords):
    resultado = []

    for chunk in chunks:
        chunk_id  = str(chunk["id"])
        contenido = chunk["contenido"]

        if es_chunk_coordenadas(contenido):
            continue

        if es_chunk_restaurante_con_coordenadas(contenido):
            documento = strip_coordenadas(contenido)
        else:
            documento = contenido

        metadatos: dict = {"chunk_id": chunk["id"]}

        prefijo = get_entity_prefix(contenido)
        if prefijo and prefijo in mapa_coords:
            lat, lon = mapa_coords[prefijo]
            if lat is not None:
                metadatos["latitud"]  = lat
                metadatos["longitud"] = lon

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


def indexar_en_chroma(chunks_preparados):
    chroma_client = chromadb.PersistentClient(path=CHROMA_DIR)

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


def main():
    print(f"[INFO] Cargando chunks desde '{CHUNKS_FILE}'...")
    with open(CHUNKS_FILE, encoding="utf-8") as f:
        chunks = json.load(f)
    print(f"[INFO] Total chunks en archivo: {len(chunks)}")

    mapa_coords = construir_mapa_coordenadas(chunks)
    print(f"[INFO] Entidades con coordenadas encontradas: {len(mapa_coords)}")

    chunks_preparados = preparar_chunks(chunks, mapa_coords)
    print(f"[INFO] Chunks a indexar (tras filtrado): {len(chunks_preparados)}")
    print(f"[INFO] Chunks omitidos (coordenadas standalone): {len(chunks) - len(chunks_preparados)}")

    indexar_en_chroma(chunks_preparados)


if __name__ == "__main__":
    main()