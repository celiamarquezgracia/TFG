"""
reindexar_completo.py
=====================
Crea la coleccion desde cero y hace upsert de todos los vectores
que ya están en la embeddings_queue (sin llamar a ninguna API externa).

El parche SQLite (topic) se aplica DESPUES de crear la coleccion para
no interferir con el INSERT de ChromaDB.
"""
import sys, os, sqlite3, struct
sys.stdout.reconfigure(encoding="utf-8")

os.environ["CHROMA_SEGMENT_HNSW_SYNC_THRESHOLD"] = "1"
import chromadb

CHROMA_DIR      = os.path.join(os.path.dirname(os.path.abspath(__file__)), "chroma_db2")
SQLITE          = os.path.join(CHROMA_DIR, "chroma.sqlite3")
COLLECTION_NAME = "jaen_conocimiento"

print("=== REINDEXADO COMPLETO DESDE QUEUE ===\n")

# 1. Leer vectores, textos y metadatos desde SQLite (sin abrir ChromaDB)
conn = sqlite3.connect(SQLITE)

rows_q = conn.execute(
    "SELECT id, vector FROM embeddings_queue WHERE vector IS NOT NULL ORDER BY seq_id"
).fetchall()
print(f"Vectores en cola: {len(rows_q)}")

ids_queue = []
vectores  = []
for doc_id, blob in rows_q:
    vec = list(struct.unpack(f"{len(blob)//4}f", blob))
    ids_queue.append(str(doc_id))
    vectores.append(vec)

n_dim = len(vectores[0])
print(f"Dimensiones: {n_dim}")

textos_por_id = {}
for fid, texto in conn.execute("SELECT id, c0 FROM embedding_fulltext_search_content"):
    textos_por_id[str(fid)] = texto
print(f"Textos: {len(textos_por_id)}")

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

# 2. Abrir ChromaDB SIN parche previo y crear coleccion
print("\nAbriendo ChromaDB sin parche previo...")
client = chromadb.PersistentClient(path=CHROMA_DIR)

existing = [c.name for c in client.list_collections()]
print(f"Colecciones existentes: {existing}")

if COLLECTION_NAME in existing:
    # Usar la existente
    col = client.get_collection(COLLECTION_NAME)
    print(f"Usando coleccion existente: {col.count()} docs")
else:
    # Crear nueva
    print("Creando coleccion nueva...")
    col = client.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )
    print(f"Coleccion creada: {COLLECTION_NAME}")

# 3. Upsert en lotes
BATCH = 50
total = len(ids_queue)
print(f"\nHaciendo upsert de {total} vectores en lotes de {BATCH}...")

for i in range(0, total, BATCH):
    b_ids  = ids_queue[i:i+BATCH]
    b_vecs = vectores[i:i+BATCH]
    b_docs = [textos_por_id.get(bid, f"doc_{bid}") for bid in b_ids]
    b_meta = [metadatos_por_id.get(bid, {}) or None for bid in b_ids]

    col.upsert(
        ids        = b_ids,
        embeddings = b_vecs,
        documents  = b_docs,
        metadatas  = b_meta,
    )
    print(f"  Lote {i//BATCH+1}/{(total+BATCH-1)//BATCH}: {i+len(b_ids)}/{total} ✓")

print(f"\n[OK] Upsert completo. Docs: {col.count()}")

# 4. Test de query
print("\nTest de query (sin filtro)...")
dummy = [0.001] * n_dim
r = col.query(query_embeddings=[dummy], n_results=5, include=["metadatas"])
n_res = len(r["ids"][0])
print(f"Resultados: {n_res}")
for m in r["metadatas"][0]:
    print(f"  tipo={m.get('tipo','?')} | {m.get('nombre_entidad','?')[:40]}")

print("\nTest de query con filtro tipo=restaurante...")
r2 = col.query(
    query_embeddings=[dummy], n_results=3,
    where={"tipo": "restaurante"}, include=["metadatas"]
)
n_res2 = len(r2["ids"][0])
print(f"Restaurantes: {n_res2}")
for m in r2["metadatas"][0]:
    print(f"  {m.get('nombre_entidad','?')[:50]}")

# 5. Archivos
print("\nArchivos en chroma_db2:")
for root, dirs, files in os.walk(CHROMA_DIR):
    for f in files:
        fp = os.path.join(root, f)
        print(f"  {os.path.relpath(fp, CHROMA_DIR)} ({os.path.getsize(fp):,} bytes)")
