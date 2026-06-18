import os
import sqlite3

import chromadb
from dotenv import load_dotenv
from openai import OpenAI

from services.geo_utils import calcular_distancia_haversine

load_dotenv()

CHROMA_DIR      = "./chroma_db2"
COLLECTION_NAME = "jaen_conocimiento"
MODEL_EMB       = "alias-qwen3-8b-embeddings"


TOP_K_SEMANTICO = 15 # cambiar si tarda mucho
DISTANCIA_SIN_COORDS = 999.0


def _asegurar_columna_topic(chroma_dir):
    sqlite_path = os.path.join(chroma_dir, "chroma.sqlite3")
    if not os.path.exists(sqlite_path):
        return

    conn = sqlite3.connect(sqlite_path)
    for tabla, sql in [
        ("collections", "ALTER TABLE collections ADD COLUMN topic TEXT NOT NULL DEFAULT ''"),
        ("segments",    "ALTER TABLE segments    ADD COLUMN topic TEXT DEFAULT ''"),
    ]:
        try:
            conn.execute(sql)
        except sqlite3.OperationalError:
            pass
    conn.commit()
    conn.close()


def get_embedding(texto):
    client = OpenAI(
        base_url=os.getenv("URL_ALEMANIA"),
        api_key=os.getenv("TOKEN"),
    )
    respuesta = client.embeddings.create(model=MODEL_EMB, input=[texto])
    return respuesta.data[0].embedding


def buscar_por_cercania(query_texto, lat_origen, lon_origen, tipo_entidad, top_n):
    # Parche de compatibilidad: asegura que la columna 'topic' exista
    _asegurar_columna_topic(CHROMA_DIR)

    # Recuperación semántica
    chroma_client = chromadb.PersistentClient(path=CHROMA_DIR)
    coleccion     = chroma_client.get_collection(name=COLLECTION_NAME)

    embedding = get_embedding(query_texto)

    resultados = coleccion.query(
        query_embeddings=[embedding],
        n_results=TOP_K_SEMANTICO,
        where={"tipo": tipo_entidad},
        include=["documents", "metadatas"],
    )

    documentos = resultados["documents"][0]
    metadatos  = resultados["metadatas"][0]

    # Quitar duplicados y calculo de distancias
    candidatos: list[dict] = []
    vistos: set[str] = set()

    for documento, meta in zip(documentos, metadatos):
        nombre_original = meta.get("nombre_entidad", "Desconocido")

        nombre_limpio = nombre_original.lower()
        
        for palabra_clave in ["visitar ", "admirar ", "almorzar en ", "cenar en "]:
            if nombre_limpio.startswith(palabra_clave):
                nombre_limpio = nombre_limpio.replace(palabra_clave, "")
        
        if "catedral" in nombre_limpio:
            nombre_limpio = "catedral de jaén"
            
        nombre_limpio = nombre_limpio.strip()

        if nombre_limpio in vistos:
            continue
        vistos.add(nombre_limpio)

        lat = meta.get("latitud")
        lon = meta.get("longitud")

        if lat is not None and lon is not None:
            distancia = calcular_distancia_haversine(
                lat_origen, lon_origen, lat, lon
            )
        else:
            distancia = DISTANCIA_SIN_COORDS

        candidatos.append({
            "nombre":       nombre_original,
            "distancia_km": round(distancia, 3),
            "texto":        documento,
        })

    # Ordenacion geografica
    candidatos.sort(key=lambda x: x["distancia_km"])
    return candidatos[:top_n]
