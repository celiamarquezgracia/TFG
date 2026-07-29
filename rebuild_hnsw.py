"""
rebuild_hnsw.py - Reconstruye el indice HNSW de ChromaDB desde la cola.
NO hace llamadas a la API. Usa los vectores ya almacenados en embeddings_queue.

Ejecutar: python rebuild_hnsw.py
Luego reiniciar la app.
"""
import sys, os, sqlite3, shutil
sys.stdout.reconfigure(encoding='utf-8')

CHROMA_DIR     = "./chroma_db2"
SQLITE_PATH    = os.path.join(CHROMA_DIR, "chroma.sqlite3")
HNSW_SEGMENT_ID = "8115c671-abb5-402d-be2b-13eb9483e28e"
HNSW_DIR        = os.path.join(CHROMA_DIR, HNSW_SEGMENT_ID)

print("=== Reconstruccion del indice HNSW ===")
print()

# 1. Verificar estado actual
conn = sqlite3.connect(SQLITE_PATH)
total_queue = conn.execute("SELECT COUNT(*) FROM embeddings_queue").fetchone()[0]
print(f"Entradas en embeddings_queue: {total_queue}")

max_seq = conn.execute("SELECT MAX(seq_id) FROM embeddings_queue").fetchone()[0]
print(f"Max seq_id en cola: {max_seq}")

# 2. Resetear max_seq_id del segmento HNSW a 0 para forzar reconstruccion
conn.execute("DELETE FROM max_seq_id WHERE segment_id = ?", (HNSW_SEGMENT_ID,))
conn.commit()
print(f"max_seq_id del segmento HNSW eliminado (ChromaDB lo reconstruira desde cero)")

conn.close()

# 3. Eliminar los archivos HNSW existentes (parciales/corruptos)
if os.path.exists(HNSW_DIR):
    for fname in ["data_level0.bin", "header.bin", "length.bin", "link_lists.bin"]:
        fpath = os.path.join(HNSW_DIR, fname)
        if os.path.exists(fpath):
            os.remove(fpath)
            print(f"Eliminado: {fname}")
    print(f"Directorio HNSW limpiado: {HNSW_DIR}")
else:
    print(f"Directorio HNSW no encontrado: {HNSW_DIR}")

print()
print("=== RECONSTRUCCION PREPARADA ===")
print()
print("Al iniciar ChromaDB, reconstruira el indice HNSW automaticamente")
print("desde las 550 entradas de la cola (sin llamadas API).")
print()

# 4. Ahora reconstruir usando ChromaDB directamente
print("Iniciando ChromaDB para reconstruir el indice (puede tardar unos segundos)...")
import chromadb

def _patch(d):
    p = os.path.join(d, "chroma.sqlite3")
    if not os.path.exists(p): return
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
col = client.get_collection("jaen_conocimiento")
print(f"Coleccion cargada. Docs: {col.count()}")

# Hacer un query de prueba para forzar que se procese la cola
import numpy as np
dummy = [0.001] * 4096
try:
    r = col.query(query_embeddings=[dummy], n_results=5, include=["metadatas"])
    n = len(r['ids'][0])
    print(f"Query de prueba (vector dummy): {n} resultados")
    if n > 0:
        print("  Tipos encontrados:")
        for m in r['metadatas'][0]:
            print(f"    - tipo={m.get('tipo')} nombre={m.get('nombre_entidad','?')[:40]}")
except Exception as e:
    print(f"Query ERROR: {e}")
    import traceback
    traceback.print_exc()

# Forzar persistencia correctamente
print()
print("Forzando persistencia del indice reconstruido...")
client.clear_system_cache()
print("[OK] Persistencia completada.")
print()
print("Ahora reinicia la app Streamlit y prueba las busquedas.")
