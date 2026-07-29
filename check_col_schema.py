import sqlite3
conn = sqlite3.connect('chroma_db2/chroma.sqlite3')
schema = conn.execute("SELECT sql FROM sqlite_master WHERE name='collections'").fetchone()
print('Schema collections:')
print(schema[0] if schema else 'NO EXISTE')
print()
schema2 = conn.execute("SELECT sql FROM sqlite_master WHERE name='segments'").fetchone()
print('Schema segments:')
print(schema2[0] if schema2 else 'NO EXISTE')
# Ver todas las columnas de collections
cols = conn.execute("PRAGMA table_info(collections)").fetchall()
print('\nColumnas collections:')
for c in cols:
    print(f'  {c}')
conn.close()
