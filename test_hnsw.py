"""test_hnsw.py - Diagnóstico del índice HNSW de ChromaDB"""
import sys, os, sqlite3
sys.stdout.reconfigure(encoding='utf-8')
from dotenv import load_dotenv
load_dotenv()

import chromadb

CHROMA_DIR = "./chroma_db2"

def patch(d):
    p = os.path.join(d, "chroma.sqlite3")
    conn = sqlite3.connect(p)
    for sql in [
        "ALTER TABLE collections ADD COLUMN topic TEXT NOT NULL DEFAULT ''",
        "ALTER TABLE segments    ADD COLUMN topic TEXT DEFAULT ''",
    ]:
        try:
            conn.execute(sql)
        except:
            pass
    conn.commit()
    conn.close()

patch(CHROMA_DIR)
client = chromadb.PersistentClient(path=CHROMA_DIR)
col = client.get_collection("jaen_conocimiento")
print(f"Docs en get(): {col.count()}")

# peek - no necesita el indice
peek = col.peek(limit=3)
print(f"Peek IDs: {peek['ids']}")
print(f"Peek tipos: {[m.get('tipo') for m in peek['metadatas']]}")

# Query con vector dummy (sin API)
dummy_emb = [0.0] * 4096
try:
    r = col.query(query_embeddings=[dummy_emb], n_results=3, include=["metadatas", "distances"])
    print(f"Query dummy: {len(r['ids'][0])} resultados")
    if r['distances'][0]:
        print(f"  distancias: {r['distances'][0][:3]}")
except Exception as e:
    print(f"Query dummy ERROR: {e}")

# Listar archivos del directorio chroma_db2
print("\nArchivos en chroma_db2:")
for item in os.listdir(CHROMA_DIR):
    full = os.path.join(CHROMA_DIR, item)
    if os.path.isdir(full):
        print(f"  [DIR]  {item}/")
        for sub in os.listdir(full):
            print(f"    {sub}")
    else:
        size = os.path.getsize(full)
        print(f"  [FILE] {item}  ({size} bytes)")
