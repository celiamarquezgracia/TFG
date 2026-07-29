import sqlite3, os

db = r"chroma_db2\chroma.sqlite3"
if not os.path.exists(db):
    print("NO EXISTE chroma_db2/chroma.sqlite3")
    exit()

conn = sqlite3.connect(db)
cur  = conn.cursor()

# Columnas de collections
cur.execute("PRAGMA table_info(collections)")
cols = [r[1] for r in cur.fetchall()]
print(f"Columnas en 'collections': {cols}")
print(f"'topic' presente: {'topic' in cols}")

# Migraciones aplicadas
cur.execute("SELECT dir, version, filename FROM migrations ORDER BY dir, version")
migs = cur.fetchall()
print(f"\nMigraciones aplicadas ({len(migs)}):")
for m in migs:
    print(f"  {m[0]:8} v{m[1]:2}  {m[2]}")

# Tipo de seq_id en max_seq_id
cur.execute("PRAGMA table_info(max_seq_id)")
seq_cols = [(r[1], r[2]) for r in cur.fetchall()]
print(f"\nColumnas de max_seq_id: {seq_cols}")

conn.close()
