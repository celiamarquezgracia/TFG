"""
recuperacion_final.py
=====================
Evalúa la base de datos vectorial ChromaDB comprobando si, para cada
pregunta del conjunto de evaluación, el chunk esperado aparece entre
los k resultados más similares recuperados.

Métricas calculadas:
  - Hit@1  : el chunk esperado es el 1º resultado
  - Hit@3  : el chunk esperado está entre los 3 primeros resultados
  - Hit@5  : el chunk esperado está entre los 5 primeros resultados
  - MRR    : Mean Reciprocal Rank (posición media inversa del chunk esperado)

Casos especiales gestionados:
  - Entradas sin campo "chunk" → se omiten.
  - Chunks de coordenadas standalone (no indexados) → se omiten y se avisa.
  - Chunks de restaurante con coordenadas → se comparan sin la parte de coords,
    igual que como se almacenaron en la bbdd.
"""

import json
import os
import re
import sys

import chromadb
from dotenv import load_dotenv
from openai import OpenAI

# ---------------------------------------------------------------------------
# Configuración  (mismos valores que en embeddings2.py)
# ---------------------------------------------------------------------------
load_dotenv()

URL       = os.getenv("URL_ALEMANIA")
TOKEN     = os.getenv("TOKEN")
MODEL_EMB = "alias-qwen3-8b-embeddings"

CHROMA_DIR      = "./chroma_db2"
COLLECTION_NAME = "jaen_conocimiento"

EVAL_FILE = "conjunto_evaluacion_final.json"

# Número de resultados a recuperar por consulta
TOP_K = 5

# ---------------------------------------------------------------------------
# Cliente de embeddings
# ---------------------------------------------------------------------------
client_emb = OpenAI(base_url=URL, api_key=TOKEN)


def get_embedding(text: str) -> list[float]:
    """Obtiene el embedding de un texto desde el servidor alemán."""
    response = client_emb.embeddings.create(model=MODEL_EMB, input=[text])
    return response.data[0].embedding


# ---------------------------------------------------------------------------
# Utilidades de normalización de chunks
# (misma lógica que embeddings2.py para comparar correctamente)
# ---------------------------------------------------------------------------

COORD_STANDALONE_RE = re.compile(
    r"^(?:Lugar|Hotel):\s*[^.]+\.\s*[Cc]oordenadas:\s*\{"
)
RESTAURANTE_COORD_RE = re.compile(r"[Cc]oordenadas:\s*\{[^}]+\}")


def es_coordenada_standalone(chunk: str) -> bool:
    """True si el chunk es un registro de coordenadas que NO fue indexado."""
    return bool(COORD_STANDALONE_RE.match(chunk))


def normalizar_texto(texto: str) -> str:
    """
    Normalización para comparar chunks del JSON de evaluación con los
    documentos indexados en ChromaDB:
      1. Colapsa espacios múltiples y saltos de línea.
      2. Elimina '. ' que aparece justo después de un separador de campo
         (p.ej. 'Descripción: . Es la única' → 'Descripción: Es la única').
    """
    t = " ".join(texto.split())
    t = re.sub(r":\s*\.\s+", ": ", t)   # ': . Texto' → ': Texto'
    return t


def similitud_jaccard(a: str, b: str) -> float:
    """Similitud de Jaccard sobre conjuntos de tokens (palabras)."""
    tokens_a = set(a.split())
    tokens_b = set(b.split())
    if not tokens_a or not tokens_b:
        return 0.0
    return len(tokens_a & tokens_b) / len(tokens_a | tokens_b)


# Umbral mínimo de Jaccard para considerar que dos chunks son el mismo
JACCARD_THRESHOLD = 0.85


def chunks_coinciden(esperado: str, recuperado: str) -> bool:
    """
    Devuelve True si el chunk esperado y el recuperado se consideran iguales.
    Criterios (en orden):
      1. Igualdad exacta tras normalización.
      2. Uno contiene al otro (el JSON puede omitir el prefijo 'Lugar: X.').
      3. Similitud Jaccard >= JACCARD_THRESHOLD (variaciones menores de texto).
    """
    e = normalizar_texto(esperado)
    r = normalizar_texto(recuperado)
    if e == r:
        return True
    if e in r or r in e:
        return True
    if similitud_jaccard(e, r) >= JACCARD_THRESHOLD:
        return True
    return False


# ---------------------------------------------------------------------------
# Evaluación
# ---------------------------------------------------------------------------

def evaluar() -> None:
    # --- Cargar conjunto de evaluación ---
    print(f"[INFO] Cargando evaluación desde '{EVAL_FILE}'...")
    with open(EVAL_FILE, encoding="utf-8") as f:
        evaluacion = json.load(f)
    print(f"[INFO] Total entradas en el conjunto: {len(evaluacion)}")

    # --- Conectar a ChromaDB ---
    chroma_client = chromadb.PersistentClient(path=CHROMA_DIR)
    collection    = chroma_client.get_collection(name=COLLECTION_NAME)
    print(f"[INFO] Colección '{COLLECTION_NAME}' cargada. "
          f"Documentos indexados: {collection.count()}\n")

    # --- Filtrar entradas válidas ---
    entradas_validas     = []
    omitidas_sin_chunk   = 0
    omitidas_coordenadas = 0

    for entrada in evaluacion:
        # Sin campo chunk
        if "chunk" not in entrada:
            omitidas_sin_chunk += 1
            continue

        chunk_esperado = entrada["chunk"]

        # Chunk de coordenadas standalone → no indexado
        if es_coordenada_standalone(chunk_esperado):
            omitidas_coordenadas += 1
            continue

        # Para restaurantes con coordenadas, limpiar igual que en embeddings2.py
        if chunk_esperado.startswith("Restaurante:") and "Coordenadas:" in chunk_esperado:
            chunk_esperado = RESTAURANTE_COORD_RE.sub("", chunk_esperado).strip().rstrip(".")

        entradas_validas.append({
            "pregunta":       entrada["pregunta"],
            "chunk_esperado": chunk_esperado,
        })

    print(f"[INFO] Entradas omitidas (sin campo 'chunk'):        {omitidas_sin_chunk}")
    print(f"[INFO] Entradas omitidas (chunk de coordenadas):     {omitidas_coordenadas}")
    print(f"[INFO] Entradas a evaluar:                           {len(entradas_validas)}\n")

    if not entradas_validas:
        print("[ERROR] No hay entradas válidas para evaluar.")
        sys.exit(1)

    # --- Bucle de evaluación ---
    hits_1  = 0
    hits_3  = 0
    hits_5  = 0
    rr_sum  = 0.0
    fallos  = []  # guardamos los primeros fallos para mostrarlos

    total = len(entradas_validas)

    for i, entrada in enumerate(entradas_validas, start=1):
        pregunta       = entrada["pregunta"]
        chunk_esperado = entrada["chunk_esperado"]

        # Obtener embedding de la pregunta
        query_embedding = get_embedding(pregunta)

        # Recuperar top-k de ChromaDB
        resultados = collection.query(
            query_embeddings=[query_embedding],
            n_results=TOP_K,
            include=["documents"],
        )
        documentos_recuperados = resultados["documents"][0]  # lista de strings

        # Comprobar si el chunk esperado coincide con algún resultado recuperado.
        # chunks_coinciden() maneja: igualdad exacta, substring y similitud Jaccard.
        rank = None
        for pos, doc in enumerate(documentos_recuperados, start=1):
            if chunks_coinciden(chunk_esperado, doc):
                rank = pos
                break

        if rank is not None:
            rr_sum += 1.0 / rank
            if rank == 1:
                hits_1 += 1
            if rank <= 3:
                hits_3 += 1
            if rank <= 5:
                hits_5 += 1
        else:
            rr_sum += 0.0
            if len(fallos) < 5:  # guardar solo los primeros 5 fallos
                fallos.append({
                    "pregunta":      pregunta,
                    "esperado":      chunk_esperado[:120] + "...",
                    "recuperado_1":  documentos_recuperados[0][:120] + "..." if documentos_recuperados else "—",
                })

        # Progreso cada 50 preguntas
        if i % 50 == 0 or i == total:
            print(f"  [{i}/{total}] Hit@1={hits_1/i:.3f}  Hit@3={hits_3/i:.3f}  "
                  f"Hit@5={hits_5/i:.3f}  MRR={rr_sum/i:.3f}", flush=True)

    # --- Resultados finales ---
    print("\n" + "=" * 60)
    print("RESULTADOS FINALES")
    print("=" * 60)
    print(f"  Total preguntas evaluadas : {total}")
    print(f"  Hit@1                     : {hits_1/total:.4f}  ({hits_1}/{total})")
    print(f"  Hit@3                     : {hits_3/total:.4f}  ({hits_3}/{total})")
    print(f"  Hit@5                     : {hits_5/total:.4f}  ({hits_5}/{total})")
    print(f"  MRR                       : {rr_sum/total:.4f}")
    print("=" * 60)

    # --- Mostrar ejemplos de fallos ---
    if fallos:
        print(f"\nEjemplos de fallos (primeros {len(fallos)}):")
        for j, fallo in enumerate(fallos, start=1):
            print(f"\n  [{j}] Pregunta  : {fallo['pregunta']}")
            print(f"       Esperado  : {fallo['esperado']}")
            print(f"       Top-1 rec : {fallo['recuperado_1']}")


if __name__ == "__main__":
    evaluar()
