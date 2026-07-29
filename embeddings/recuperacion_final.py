import json
import os
import re
import sys

import chromadb
import requests
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

URL       = os.getenv("URL_ALEMANIA")
TOKEN     = os.getenv("TOKEN")
MODEL_EMB = "alias-qwen3-8b-embeddings"

CHROMA_DIR      = "./chroma_db2"
COLLECTION_NAME = "jaen_conocimiento"

EVAL_FILE = "JSON/conjunto_evaluacion_final.json"

TOP_K = 5

USE_RERANKER    = True

URL_UJA         = os.getenv("URL_UJA")
TOKEN_UJA       = os.getenv("TOKEN_UJA")
RERANKER_MODEL  = "/mnt/beegfs/sinai-data/Qwen/Qwen3-Reranker-0.6B"

TOP_K_INICIAL   = 10

DEBUG_RERANKER  = 5


client_emb = OpenAI(base_url=URL, api_key=TOKEN)


def get_embedding(text):
    response = client_emb.embeddings.create(model=MODEL_EMB, input=[text])
    return response.data[0].embedding


SYSTEM_RERANKER = (
    "Judge whether the Document meets the needs of the User based on the "
    "given Query and the Candidate Document, output yes or no, do not explain."
)


TASK_INSTRUCTION = (
    "Given a tourism question about the city of Jaén (Spain), "
    "retrieve relevant passages that answer the question."
)


def get_rerank_score(query, document):
    try:
        url_score = URL_UJA.rstrip("/") + "/score"
        prompt = (
            f"{SYSTEM_RERANKER}\n"
            f"<Instruct>: {TASK_INSTRUCTION}\n"
            f"<Query>: {query}\n"
            f"<Document>: {document}"
        )
        payload = {
            "model": RERANKER_MODEL,
            "text_1": prompt,
            "text_2": "yes",
        }
        headers = {
            "Authorization": f"Bearer {TOKEN_UJA}",
            "Content-Type": "application/json",
        }
        resp = requests.post(url_score, json=payload, headers=headers, timeout=60)
        resp.raise_for_status()
        return resp.json()["data"][0]["score"]
    except Exception as e:
        print(f"\n[WARN] Error en reranker: {e}")
        return 0.0


def rerank(query, documentos, debug):
    scores = [get_rerank_score(query, doc) for doc in documentos]

    if debug:
        print(f"\n  [DEBUG reranker] Query: {query[:80]}")
        for doc, sc in zip(documentos, scores):
            print(f"    score={sc:.4f} | {doc[:80]}")

    pares = sorted(zip(documentos, scores), key=lambda x: x[1], reverse=True)
    return [doc for doc, _ in pares]



COORD_STANDALONE_RE = re.compile(
    r"^(?:Lugar|Hotel):\s*[^.]+\.\s*[Cc]oordenadas:\s*\{"
)
RESTAURANTE_COORD_RE = re.compile(r"[Cc]oordenadas:\s*\{[^}]+\}")


def es_coordenada_standalone(chunk: str) -> bool:
    """True si el chunk es un registro de coordenadas que NO fue indexado."""
    return bool(COORD_STANDALONE_RE.match(chunk))


def normalizar_texto(texto): # Junta espacios múltiples y elimina algunos puntos que hay al principio de la descripción
    t = " ".join(texto.split())
    t = re.sub(r":\s*\.\s+", ": ", t)   # ': . Texto' → ': Texto'
    return t


def similitud_jaccard(a, b):
    tokens_a = set(a.split())
    tokens_b = set(b.split())
    if not tokens_a or not tokens_b:
        return 0.0
    return len(tokens_a & tokens_b) / len(tokens_a | tokens_b)

JACCARD_THRESHOLD = 0.85

def chunks_coinciden(esperado, recuperado): # True si ambos chunks son considerados iguales
    e = normalizar_texto(esperado)
    r = normalizar_texto(recuperado)
    if e == r:
        return True
    if e in r or r in e:
        return True
    if similitud_jaccard(e, r) >= JACCARD_THRESHOLD:
        return True
    return False


def evaluar():
    print(f"[INFO] Cargando evaluación desde '{EVAL_FILE}'...")
    with open(EVAL_FILE, encoding="utf-8") as f:
        evaluacion = json.load(f)
    print(f"[INFO] Total entradas en el conjunto: {len(evaluacion)}")

    chroma_client = chromadb.PersistentClient(path=CHROMA_DIR)
    collection    = chroma_client.get_collection(name=COLLECTION_NAME)
    print(f"[INFO] Colección '{COLLECTION_NAME}' cargada. "
          f"Documentos indexados: {collection.count()}\n")

    entradas_validas     = []
    omitidas_sin_chunk   = 0
    omitidas_coordenadas = 0

    for entrada in evaluacion:
        if "chunk" not in entrada:
            omitidas_sin_chunk += 1
            continue

        chunk_esperado = entrada["chunk"]

        if es_coordenada_standalone(chunk_esperado):
            omitidas_coordenadas += 1
            continue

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

    hits_1  = 0
    hits_3  = 0
    hits_5  = 0
    rr_sum  = 0.0
    fallos  = []  # guardamos los primeros fallos para mostrarlos

    modo = f"reranker ON  (top{TOP_K_INICIAL}→top{TOP_K})" if USE_RERANKER else f"reranker OFF (top{TOP_K})"
    print(f"[INFO] Modo de recuperación: {modo}\n")

    total = len(entradas_validas)

    for i, entrada in enumerate(entradas_validas, start=1):
        pregunta       = entrada["pregunta"]
        chunk_esperado = entrada["chunk_esperado"]

        # Obtener embedding de la pregunta
        query_embedding = get_embedding(pregunta)

        # Recuperar candidatos de ChromaDB
        n_candidatos = TOP_K_INICIAL if USE_RERANKER else TOP_K
        resultados = collection.query(
            query_embeddings=[query_embedding],
            n_results=n_candidatos,
            include=["documents"],
        )
        documentos_recuperados = resultados["documents"][0]

        if USE_RERANKER:
            debug_this = (DEBUG_RERANKER > 0 and i <= DEBUG_RERANKER)
            documentos_recuperados = rerank(pregunta, documentos_recuperados, debug=debug_this)[:TOP_K]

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

    # Resultados finales
    print("\n" + "=" * 60)
    print("RESULTADOS FINALES")
    print("=" * 60)
    print(f"  Total preguntas evaluadas : {total}")
    print(f"  Hit@1                     : {hits_1/total:.4f}  ({hits_1}/{total})")
    print(f"  Hit@3                     : {hits_3/total:.4f}  ({hits_3}/{total})")
    print(f"  Hit@5                     : {hits_5/total:.4f}  ({hits_5}/{total})")
    print(f"  MRR                       : {rr_sum/total:.4f}")
    print("=" * 60)

    # Fallos
    if fallos:
        print(f"\nEjemplos de fallos (primeros {len(fallos)}):")
        for j, fallo in enumerate(fallos, start=1):
            print(f"\n  [{j}] Pregunta  : {fallo['pregunta']}")
            print(f"       Esperado  : {fallo['esperado']}")
            print(f"       Top-1 rec : {fallo['recuperado_1']}")


if __name__ == "__main__":
    evaluar()
