"""
prueba_recuperacion.py
======================
Script de diagnóstico para inspeccionar el contenido de la base de datos
vectorial ChromaDB: qué hay indexado, cómo son los metadatos, y cómo
responde a consultas de prueba.

Ejecutar desde la raíz del proyecto:
    python embeddings/prueba_recuperacion.py
"""

import os
import sys

os.environ["PYTHONUTF8"] = "1"
sys.stdout.reconfigure(encoding="utf-8")

import json
from collections import Counter

import chromadb
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

# ---------------------------------------------------------------------------
# Configuración (misma que el agente)
# ---------------------------------------------------------------------------
CHROMA_DIR      = "./chroma_db2"
COLLECTION_NAME = "jaen_conocimiento"
URL_ALEMANIA    = os.getenv("URL_ALEMANIA")
TOKEN           = os.getenv("TOKEN")
MODEL_EMB       = "alias-qwen3-8b-embeddings"


def separador(titulo: str = "", ancho: int = 60) -> None:
    if titulo:
        lado = (ancho - len(titulo) - 2) // 2
        print("\n" + "═" * lado + f" {titulo} " + "═" * lado)
    else:
        print("\n" + "─" * ancho)


# ---------------------------------------------------------------------------
# 1. RESUMEN GENERAL
# ---------------------------------------------------------------------------
def resumen_general(col) -> list[dict]:
    separador("RESUMEN GENERAL")
    total = col.count()
    print(f"  Total de chunks indexados : {total}")

    # Obtener todos los metadatos (sin documentos ni embeddings para ser rápido)
    datos = col.get(limit=total, include=["metadatas", "documents"])
    metas = datos["metadatas"]
    docs  = datos["documents"]
    ids   = datos["ids"]
    return metas, docs, ids


# ---------------------------------------------------------------------------
# 2. DISTRIBUCIÓN POR TIPO
# ---------------------------------------------------------------------------
def distribucion_tipos(metas: list[dict]) -> None:
    separador("DISTRIBUCIÓN POR TIPO")
    tipos = Counter(m.get("tipo", "sin_tipo") for m in metas)
    for tipo, n in tipos.most_common():
        barra = "█" * (n // 2)
        print(f"  {tipo:<15} {n:>4} chunks  {barra}")


# ---------------------------------------------------------------------------
# 3. ANÁLISIS DE COORDENADAS
# ---------------------------------------------------------------------------
def analisis_coordenadas(metas: list[dict]) -> None:
    separador("COORDENADAS")
    con_coords = sum(1 for m in metas if m.get("latitud"))
    sin_coords = len(metas) - con_coords
    print(f"  Con coordenadas  : {con_coords} ({con_coords/len(metas)*100:.1f}%)")
    print(f"  Sin coordenadas  : {sin_coords} ({sin_coords/len(metas)*100:.1f}%)")

    # Rango de coordenadas (para detectar datos fuera de Jaén)
    lats = [m["latitud"]  for m in metas if m.get("latitud")]
    lons = [m["longitud"] for m in metas if m.get("longitud")]
    if lats:
        print(f"\n  Latitud  → min: {min(lats):.4f}  max: {max(lats):.4f}  (Jaén ≈ 37.76)")
        print(f"  Longitud → min: {min(lons):.4f}  max: {max(lons):.4f}  (Jaén ≈ -3.79)")


# ---------------------------------------------------------------------------
# 4. LISTADO DE ENTIDADES
# ---------------------------------------------------------------------------
def listado_entidades(metas: list[dict]) -> None:
    separador("ENTIDADES INDEXADAS")

    por_tipo: dict[str, list[str]] = {}
    for m in metas:
        tipo   = m.get("tipo", "sin_tipo")
        nombre = m.get("nombre_entidad", None)
        if nombre:
            por_tipo.setdefault(tipo, [])
            if nombre not in por_tipo[tipo]:
                por_tipo[tipo].append(nombre)

    for tipo, nombres in sorted(por_tipo.items()):
        print(f"\n  [{tipo.upper()}] — {len(nombres)} entidades:")
        for n in sorted(nombres):
            print(f"    · {n}")


# ---------------------------------------------------------------------------
# 5. MUESTRA DE METADATOS REALES
# ---------------------------------------------------------------------------
def muestra_metadatos(metas: list[dict], docs: list[str], ids: list[str], n: int = 5) -> None:
    separador(f"EJEMPLO DE {n} CHUNKS CON SUS METADATOS")
    for i in range(min(n, len(metas))):
        print(f"\n  ── Chunk #{ids[i]} ──")
        print(f"  Metadatos : {json.dumps(metas[i], ensure_ascii=False)}")
        texto_preview = docs[i][:120].replace("\n", " ")
        print(f"  Texto     : {texto_preview}...")


# ---------------------------------------------------------------------------
# 6. PRUEBA DE RECUPERACIÓN CON EMBEDDING REAL
# ---------------------------------------------------------------------------
def prueba_recuperacion(col, query: str) -> None:
    separador(f"PRUEBA DE RECUPERACIÓN")
    print(f"  Query: \"{query}\"")

    client_emb = OpenAI(base_url=URL_ALEMANIA, api_key=TOKEN)
    print("  Generando embedding... ", end="", flush=True)
    resp = client_emb.embeddings.create(model=MODEL_EMB, input=[query])
    embedding = resp.data[0].embedding
    print(f"OK (dimensión: {len(embedding)})")

    resultados = col.query(
        query_embeddings=[embedding],
        n_results=3,
        include=["documents", "metadatas", "distances"],
    )

    print("\n  Top-3 resultados más similares:\n")
    for i, (doc, meta, dist) in enumerate(zip(
        resultados["documents"][0],
        resultados["metadatas"][0],
        resultados["distances"][0],
    )):
        score = 1 - dist  # distancia coseno → similitud
        print(f"  [{i+1}] similitud={score:.4f}")
        print(f"       tipo={meta.get('tipo','?')}  entidad={meta.get('nombre_entidad','?')}")
        lat = meta.get("latitud", "—")
        lon = meta.get("longitud", "—")
        print(f"       coords=({lat}, {lon})")
        print(f"       texto: {doc[:100].replace(chr(10),' ')}...")
        print()


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------
def main() -> None:
    print("\n" + "═" * 60)
    print("   Diagnóstico de la Base de Datos Vectorial — Jaén RAG")
    print("═" * 60)

    chroma_client = chromadb.PersistentClient(path=CHROMA_DIR)
    col = chroma_client.get_collection(name=COLLECTION_NAME)

    metas, docs, ids = resumen_general(col)
    distribucion_tipos(metas)
    analisis_coordenadas(metas)
    listado_entidades(metas)
    muestra_metadatos(metas, docs, ids, n=22)

    separador()
    print("\n  ¿Quieres probar una consulta de recuperación real? (s/n): ", end="")
    resp = input().strip().lower()
    if resp == "s":
        print("  Escribe tu consulta: ", end="")
        query = input().strip()
        if query:
            prueba_recuperacion(col, query)

    separador()
    print("\n  Diagnóstico completado.\n")


if __name__ == "__main__":
    main()
