"""
debug_queue.py - Inspecciona si embeddings_queue guarda los vectores reales
"""
import sys, os, sqlite3, struct
sys.stdout.reconfigure(encoding="utf-8")

CHROMA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "chroma_db2")
conn = sqlite3.connect(os.path.join(CHROMA_DIR, "chroma.sqlite3"))

# Schema de embeddings_queue
cols = conn.execute("PRAGMA table_info(embeddings_queue)").fetchall()
print("Columnas embeddings_queue:")
for c in cols:
    print(f"  {c}")

print()

# Muestra de las primeras 3 filas
rows = conn.execute("SELECT seq_id, operation, encoding, id FROM embeddings_queue LIMIT 3").fetchall()
print("Primeras 3 filas (sin embedding):")
for r in rows:
    print(f"  seq_id={r[0]} op={r[1]} enc={r[2]} id={r[3]}")

print()

# Intenta ver si hay columna de embedding real
try:
    row = conn.execute("SELECT seq_id, embedding FROM embeddings_queue LIMIT 1").fetchone()
    if row[1] is None:
        print("embedding == NULL (no guarda vectores en la cola)")
    else:
        blob = row[1]
        print(f"embedding BLOB de {len(blob)} bytes")
        # Intentar decodificar como float32
        n_floats = len(blob) // 4
        floats = struct.unpack(f"{n_floats}f", blob)
        print(f"  -> {n_floats} floats (dimensiones del vector: {n_floats})")
        print(f"  -> Primeros 5 valores: {floats[:5]}")
except Exception as e:
    print(f"Error leyendo embedding: {e}")

conn.close()
