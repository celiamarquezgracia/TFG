"""test_sqlite.py - Inspecciona las tablas SQLite de ChromaDB"""
import sys, sqlite3
sys.stdout.reconfigure(encoding='utf-8')

conn = sqlite3.connect('./chroma_db2/chroma.sqlite3')

# Listar todas las tablas
tables = conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
print("Tablas en chroma.sqlite3:", [t[0] for t in tables])

# Contar filas en tablas clave
for tabla in ["embeddings", "embedding_metadata", "embeddings_queue"]:
    try:
        count = conn.execute(f"SELECT COUNT(*) FROM {tabla}").fetchone()[0]
        print(f"  {tabla}: {count} filas")
    except Exception as e:
        print(f"  {tabla}: ERROR -> {e}")

# Segmentos registrados
try:
    segs = conn.execute("SELECT id, type, scope FROM segments").fetchall()
    print(f"\nSegmentos ({len(segs)}):")
    for s in segs:
        print(f"  id={s[0][:8]}... type={s[1]} scope={s[2]}")
except Exception as e:
    print(f"Segmentos ERROR: {e}")

# Verificar max_seq_id por segmento
try:
    msq = conn.execute("SELECT segment_id, seq_id FROM max_seq_id").fetchall()
    print(f"\nmax_seq_id ({len(msq)}):")
    for m in msq:
        print(f"  segment={m[0][:8]}... seq_id={m[1]}")
except Exception as e:
    print(f"max_seq_id ERROR: {e}")

conn.close()
