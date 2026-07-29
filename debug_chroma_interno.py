"""
debug_chroma_interno.py
-----------------------
Diagnóstico profundo del estado interno de ChromaDB 0.4.14:
- ¿Tiene el HNSW los vectores en memoria?
- ¿El _persist() guarda archivos?
- ¿Qué contiene index_metadata.pickle?
"""
import sys, os, pickle
sys.stdout.reconfigure(encoding="utf-8")

# Setear ANTES de importar chromadb
os.environ["CHROMA_SEGMENT_HNSW_SYNC_THRESHOLD"] = "1"
import chromadb

CHROMA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "chroma_db2")

# 1. Ver que hay en el pickle
for root, dirs, files in os.walk(CHROMA_DIR):
    for f in files:
        fp = os.path.join(root, f)
        size = os.path.getsize(fp)
        print(f"  {fp} ({size} bytes)")
        if f.endswith(".pickle"):
            try:
                with open(fp, "rb") as fh:
                    data = pickle.load(fh)
                print(f"    Pickle contenido: {type(data)} = {str(data)[:200]}")
            except Exception as e:
                print(f"    Pickle ERROR: {e}")

print()

# 2. Abrir cliente y ver el estado interno del HNSW
import sqlite3
conn = sqlite3.connect(os.path.join(CHROMA_DIR, "chroma.sqlite3"))
segs = conn.execute("SELECT id, type FROM segments").fetchall()
print("Segmentos en DB:")
for s in segs:
    print(f"  {s[0]} -> {s[1]}")
max_seq = conn.execute("SELECT segment_id, seq_id FROM max_seq_id").fetchall()
print(f"max_seq_id: {max_seq}")
conn.close()

print()

# 3. Crear cliente y ver estado del HNSW en memoria
client = chromadb.PersistentClient(path=CHROMA_DIR)
col = client.get_collection("jaen_conocimiento")
print(f"Coleccion: {col.count()} docs")

# Acceder al segmento HNSW via API interna
try:
    from chromadb.segment.impl.manager.local import LocalSegmentManager
    from chromadb.types import SegmentScope

    seg_manager = client._system.instance(LocalSegmentManager)
    col_id = col.id
    print(f"Collection ID: {col_id}")

    seg_cache = seg_manager._segment_cache.get(col_id, {})
    print(f"Segmentos en cache: {list(seg_cache.keys())}")

    vector_seg_def = seg_cache.get(SegmentScope.VECTOR)
    if vector_seg_def:
        hnsw = seg_manager._instance(vector_seg_def)
        print(f"HNSW instance type: {type(hnsw).__name__}")

        # Ver cuántos elementos tiene el índice en memoria
        if hasattr(hnsw, '_index') and hnsw._index is not None:
            n = hnsw._index.get_current_count()
            print(f"Elementos en HNSW._index: {n}")
        else:
            print("HNSW._index es None o no existe")

        # Intentar _persist()
        if hasattr(hnsw, '_persist'):
            print("Llamando _persist()...")
            hnsw._persist()
            print("_persist() ejecutado")
        else:
            print("_persist() no existe en esta clase")
    else:
        print("No hay segmento VECTOR en cache")
except Exception as e:
    import traceback
    print(f"Error en debug interno: {e}")
    traceback.print_exc()

print()

# 4. Verificar archivos DESPUES de _persist()
print("Archivos DESPUES de _persist():")
for root, dirs, files in os.walk(CHROMA_DIR):
    for f in files:
        fp = os.path.join(root, f)
        size = os.path.getsize(fp)
        print(f"  {fp} ({size} bytes)")

# 5. Probar query
dummy = [0.001] * 4096
try:
    r = col.query(query_embeddings=[dummy], n_results=3)
    print(f"\nQuery resultados: {len(r['ids'][0])}")
except Exception as e:
    print(f"\nQuery ERROR: {e}")
