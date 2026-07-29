"""
rebuild_desde_queue.py
======================
Reconstruye el índice HNSW directamente desde los vectores almacenados
en la tabla embeddings_queue de ChromaDB, sin llamar a ninguna API externa.

Los vectores están en la columna 'vector' (BLOB de floats FLOAT32).
"""
import sys, os, sqlite3, struct, time
sys.stdout.reconfigure(encoding="utf-8")

# CRITICO: antes de importar chromadb
os.environ["CHROMA_SEGMENT_HNSW_SYNC_THRESHOLD"] = "1"
import chromadb

CHROMA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "chroma_db2")
SQLITE     = os.path.join(CHROMA_DIR, "chroma.sqlite3")
COLLECTION_NAME = "jaen_conocimiento"

print("=== RECONSTRUCCIÓN HNSW DESDE COLA ===\n")

# 1. Leer todos los vectores + documentos + metadatos de la cola
conn = sqlite3.connect(SQLITE)

# Ver tamaño de un vector para confirmar dimensiones
sample = conn.execute("SELECT vector FROM embeddings_queue WHERE vector IS NOT NULL LIMIT 1").fetchone()
if sample:
    n_bytes = len(sample[0])
    n_dim   = n_bytes // 4
    print(f"Vector sample: {n_bytes} bytes → {n_dim} dimensiones")
else:
    print("ERROR: no hay vectores en la cola")
    sys.exit(1)

# Leer todas las filas ordenadas por seq_id
rows = conn.execute(
    "SELECT id, vector, metadata FROM embeddings_queue ORDER BY seq_id"
).fetchall()
print(f"Total filas en cola: {len(rows)}")

# Parsear vectores
docs_ids  = []
vectores  = []
metadatos_raw = []

for doc_id, vec_blob, meta_str in rows:
    if vec_blob is None:
        continue
    n_floats = len(vec_blob) // 4
    vec = list(struct.unpack(f"{n_floats}f", vec_blob))
    docs_ids.append(doc_id)
    vectores.append(vec)
    metadatos_raw.append(meta_str)

print(f"Vectores parseados: {len(vectores)}")
conn.close()

# 2. Leer documentos + metadatos reales desde embedding_metadata
conn2 = sqlite3.connect(SQLITE)

# Columnas de embedding_metadata
cols = conn2.execute("PRAGMA table_info(embedding_metadata)").fetchall()
print(f"\nColumnas embedding_metadata: {[c[1] for c in cols]}")

# Intentar recuperar texto del documento y metadata por id
metadatos_por_id = {}
textos_por_id    = {}

try:
    # En chromadb 0.4.x el texto suele estar en embedding_fulltext_search
    fts_cols = conn2.execute("PRAGMA table_info(embedding_fulltext_search_content)").fetchall()
    print(f"Columnas fts_content: {[c[1] for c in fts_cols]}")

    fts_rows = conn2.execute("SELECT id, c0 FROM embedding_fulltext_search_content").fetchall()
    print(f"Filas fts_content: {len(fts_rows)}")
    for fid, texto in fts_rows:
        textos_por_id[str(fid)] = texto
except Exception as e:
    print(f"No FTS: {e}")

# Metadatos reales
meta_rows = conn2.execute(
    "SELECT id, key, string_value, int_value, float_value FROM embedding_metadata"
).fetchall()
print(f"Filas embedding_metadata: {len(meta_rows)}")
for eid, key, sv, iv, fv in meta_rows:
    eid = str(eid)
    if eid not in metadatos_por_id:
        metadatos_por_id[eid] = {}
    val = sv if sv is not None else (iv if iv is not None else fv)
    metadatos_por_id[eid][key] = val

# Resolver texto
print(f"IDs con texto: {len(textos_por_id)}")
print(f"IDs con metadatos: {len(metadatos_por_id)}")

conn2.close()

# 3. Eliminar y recrear la colección con los vectores de la cola
print("\nRecreando colección ChromaDB...")

# Parche SQLite
import sqlite3 as _sq
def _patch(d):
    p = os.path.join(d, "chroma.sqlite3")
    c = _sq.connect(p)
    for sql in [
        "ALTER TABLE collections ADD COLUMN topic TEXT NOT NULL DEFAULT ''",
        "ALTER TABLE segments    ADD COLUMN topic TEXT DEFAULT ''",
    ]:
        try: c.execute(sql)
        except: pass
    c.commit(); c.close()

_patch(CHROMA_DIR)
client = chromadb.PersistentClient(path=CHROMA_DIR)

# Eliminar colección existente
existing = [c.name for c in client.list_collections()]
if COLLECTION_NAME in existing:
    print(f"Eliminando colección existente...")
    client.delete_collection(COLLECTION_NAME)

col = client.create_collection(
    name=COLLECTION_NAME,
    metadata={"hnsw:space": "cosine"},
)
print(f"Colección creada: {COLLECTION_NAME}")

# 4. Añadir en lotes de 50
BATCH = 50
total = len(docs_ids)
print(f"\nAñadiendo {total} vectores en lotes de {BATCH}...")

for i in range(0, total, BATCH):
    batch_ids  = docs_ids[i:i+BATCH]
    batch_vecs = vectores[i:i+BATCH]

    # Metadatos y documentos
    batch_meta = []
    batch_docs = []
    for bid in batch_ids:
        m = metadatos_por_id.get(str(bid), {})
        # Convertir ints/floats que puedan ser numpy o mixed
        m_clean = {k: (str(v) if not isinstance(v, (str, int, float, bool)) else v)
                   for k, v in m.items()}
        batch_meta.append(m_clean)
        batch_docs.append(textos_por_id.get(str(bid), f"doc_{bid}"))

    col.add(
        ids        = [str(bid) for bid in batch_ids],
        embeddings = batch_vecs,
        documents  = batch_docs,
        metadatas  = batch_meta,
    )
    print(f"  Lote {i//BATCH+1}/{(total+BATCH-1)//BATCH} ✓  ({i+len(batch_ids)}/{total})")

print(f"\n[OK] {col.count()} documentos indexados")

# 5. Verificar con query
print("Verificando con query de prueba...")
dummy = [0.001] * n_dim
try:
    r = col.query(query_embeddings=[dummy], n_results=5, include=["metadatas"])
    n_res = len(r["ids"][0])
    print(f"Query sin filtro: {n_res} resultados")
    for m in r["metadatas"][0][:3]:
        print(f"  tipo={m.get('tipo','?')} nombre={m.get('nombre_entidad','?')[:40]}")
except Exception as e:
    print(f"Query ERROR: {e}")
    import traceback; traceback.print_exc()

# 6. Listar archivos finales
print("\nArchivos en chroma_db2:")
for root, dirs, files in os.walk(CHROMA_DIR):
    for f in files:
        fp = os.path.join(root, f)
        print(f"  {os.path.relpath(fp, CHROMA_DIR)} ({os.path.getsize(fp):,} bytes)")
