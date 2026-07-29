"""
fix_hnsw_seq.py - Inserta max_seq_id para el segmento HNSW
Esto le dice a ChromaDB que el indice vectorial esta sincronizado con la cola.
"""
import sys, sqlite3, os
sys.stdout.reconfigure(encoding='utf-8')

CHROMA_DB = "./chroma_db2/chroma.sqlite3"
HNSW_SEGMENT_ID = "8115c671-abb5-402d-be2b-13eb9483e28e"

conn = sqlite3.connect(CHROMA_DB)

# Ver estado actual
print("Estado actual de max_seq_id:")
rows = conn.execute("SELECT segment_id, seq_id FROM max_seq_id").fetchall()
for r in rows:
    print(f"  segment={r[0][:8]}... seq_id={r[1]}")

# Ver cuantos items hay en la cola
total_queue = conn.execute("SELECT COUNT(*) FROM embeddings_queue").fetchone()[0]
print(f"\nEntradas en embeddings_queue: {total_queue}")

# Ver el max seq_id de la cola
max_seq = conn.execute("SELECT MAX(seq_id) FROM embeddings_queue").fetchone()[0]
print(f"Max seq_id en cola: {max_seq}")

# Insertar el max_seq_id para el segmento HNSW si no existe
existing = conn.execute(
    "SELECT seq_id FROM max_seq_id WHERE segment_id = ?", (HNSW_SEGMENT_ID,)
).fetchone()

if existing:
    print(f"\nYa existe max_seq_id para HNSW: {existing[0]}")
    print("Actualizando al valor maximo de la cola...")
    conn.execute(
        "UPDATE max_seq_id SET seq_id = ? WHERE segment_id = ?",
        (max_seq, HNSW_SEGMENT_ID)
    )
else:
    print(f"\nInsertando max_seq_id={max_seq} para segmento HNSW...")
    conn.execute(
        "INSERT INTO max_seq_id (segment_id, seq_id) VALUES (?, ?)",
        (HNSW_SEGMENT_ID, max_seq)
    )

conn.commit()

# Verificar
print("\nEstado DESPUES de max_seq_id:")
rows = conn.execute("SELECT segment_id, seq_id FROM max_seq_id").fetchall()
for r in rows:
    print(f"  segment={r[0][:8]}... seq_id={r[1]}")

conn.close()
print("\n[OK] Hecho. Reinicia la app y prueba de nuevo.")
