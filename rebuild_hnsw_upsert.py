"""
rebuild_hnsw_upsert.py
======================
Reconstruye el índice HNSW haciendo upsert de los vectores ya existentes
en la colección. NO borra ni recrea la colección; solo actualiza el HNSW.

Los vectores se leen de la tabla embeddings_queue (columna 'vector', BLOB FLOAT32).
Los textos se leen de embedding_fulltext_search_content.
Los metadatos se leen de embedding_metadata.
"""
import sys, os, sqlite3, struct
sys.stdout.reconfigure(encoding="utf-8")

# CRITICO: antes de importar chromadb para que SYNC_THRESHOLD=1 surta efecto
os.environ["CHROMA_SEGMENT_HNSW_SYNC_THRESHOLD"] = "1"
import chromadb

CHROMA_DIR      = os.path.join(os.path.dirname(os.path.abspath(__file__)), "chroma_db2")
SQLITE          = os.path.join(CHROMA_DIR, "chroma.sqlite3")
COLLECTION_NAME = "jaen_conocimiento"

print("=== RECONSTRUCCIÓN HNSW (upsert sin recrear colección) ===\n")

# --------------------------------------------------------------------------
# 1. Leer vectores desde embeddings_queue
# --------------------------------------------------------------------------
conn = sqlite3.connect(SQLITE)

rows_q = conn.execute(
    "SELECT id, vector FROM embeddings_queue WHERE vector IS NOT NULL ORDER BY seq_id"
).fetchall()
print(f"Filas con vector en cola: {len(rows_q)}")

ids_queue    = []
vectores     = []
for doc_id, blob in rows_q:
    n_floats = len(blob) // 4
    vec = list(struct.unpack(f"{n_floats}f", blob))
    ids_queue.append(str(doc_id))
    vectores.append(vec)

n_dim = len(vectores[0]) if vectores else 0
print(f"Dimensiones: {n_dim}")

# --------------------------------------------------------------------------
# 2. Leer textos (FTS) y metadatos
# --------------------------------------------------------------------------
textos_por_id = {}
try:
    for fid, texto in conn.execute("SELECT id, c0 FROM embedding_fulltext_search_content"):
        textos_por_id[str(fid)] = texto
    print(f"Textos disponibles: {len(textos_por_id)}")
except Exception as e:
    print(f"FTS no disponible: {e}")

metadatos_por_id = {}
for eid, key, sv, iv, fv, bv in conn.execute(
    "SELECT id, key, string_value, int_value, float_value, bool_value FROM embedding_metadata"
):
    eid = str(eid)
    if eid not in metadatos_por_id:
        metadatos_por_id[eid] = {}
    if sv is not None:
        metadatos_por_id[eid][key] = sv
    elif fv is not None:
        metadatos_por_id[eid][key] = float(fv)
    elif iv is not None:
        metadatos_por_id[eid][key] = int(iv)
    elif bv is not None:
        metadatos_por_id[eid][key] = bool(bv)
print(f"IDs con metadatos: {len(metadatos_por_id)}")

conn.close()

# --------------------------------------------------------------------------
# 3. Abrir la colección EXISTENTE y hacer upsert
# --------------------------------------------------------------------------
def _patch(d):
    p = os.path.join(d, "chroma.sqlite3")
    c = sqlite3.connect(p)
    for sql in [
        "ALTER TABLE collections ADD COLUMN topic TEXT NOT NULL DEFAULT ''",
        "ALTER TABLE segments    ADD COLUMN topic TEXT DEFAULT ''",
    ]:
        try: c.execute(sql)
        except: pass
    c.commit(); c.close()

_patch(CHROMA_DIR)
client = chromadb.PersistentClient(path=CHROMA_DIR)

existing = [c.name for c in client.list_collections()]
print(f"\nColecciones existentes: {existing}")

if COLLECTION_NAME not in existing:
    print(f"ERROR: colección '{COLLECTION_NAME}' no existe. Ejecuta embeddings.py primero.")
    sys.exit(1)

col = client.get_collection(COLLECTION_NAME)
print(f"Colección '{COLLECTION_NAME}': {col.count()} docs")

# --------------------------------------------------------------------------
# 4. Upsert en lotes (reconstruye el HNSW con los vectores de la cola)
# --------------------------------------------------------------------------
BATCH = 50
total = len(ids_queue)
print(f"\nHaciendo upsert de {total} vectores en lotes de {BATCH}...")
print(f"(SYNC_THRESHOLD=1 → se persiste cada elemento)\n")

for i in range(0, total, BATCH):
    b_ids  = ids_queue[i:i+BATCH]
    b_vecs = vectores[i:i+BATCH]
    b_docs = [textos_por_id.get(bid, f"doc_{bid}") for bid in b_ids]
    b_meta = [metadatos_por_id.get(bid, {}) for bid in b_ids]

    col.upsert(
        ids        = b_ids,
        embeddings = b_vecs,
        documents  = b_docs,
        metadatas  = b_meta,
    )
    print(f"  Lote {i//BATCH+1}/{(total+BATCH-1)//BATCH}: {i+len(b_ids)}/{total} ✓")

print(f"\n[OK] Upsert completo. Docs en colección: {col.count()}")

# --------------------------------------------------------------------------
# 5. Verificar con query de prueba
# --------------------------------------------------------------------------
print("\nVerificando HNSW con query de prueba...")
dummy = [0.001] * n_dim
try:
    r = col.query(query_embeddings=[dummy], n_results=5, include=["metadatas"])
    n_res = len(r["ids"][0])
    print(f"Query sin filtro: {n_res} resultados")
    for m in r["metadatas"][0]:
        print(f"  tipo={m.get('tipo','?')} | {m.get('nombre_entidad','?')[:40]}")
except Exception as e:
    import traceback
    print(f"Query ERROR: {e}")
    traceback.print_exc()

# --------------------------------------------------------------------------
# 6. Listar archivos finales (verificar .bin creados)
# --------------------------------------------------------------------------
print("\nArchivos en chroma_db2 tras upsert:")
for root, dirs, files in os.walk(CHROMA_DIR):
    for f in files:
        fp = os.path.join(root, f)
        print(f"  {os.path.relpath(fp, CHROMA_DIR)} ({os.path.getsize(fp):,} bytes)")
