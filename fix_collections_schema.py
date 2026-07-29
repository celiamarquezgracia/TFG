"""
fix_collections_schema.py
==========================
Arregla el esquema de la tabla collections añadiendo un DEFAULT a
database_id para que ChromaDB 0.4.14 pueda crear colecciones.

ChromaDB 0.4.14 no incluye database_id en su INSERT de create_collection,
pero la migración v4 crea la columna como NOT NULL (sin DEFAULT).
"""
import sys, os, sqlite3
sys.stdout.reconfigure(encoding="utf-8")

CHROMA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "chroma_db2")
SQLITE     = os.path.join(CHROMA_DIR, "chroma.sqlite3")
DEFAULT_DB_ID = "00000000-0000-0000-0000-000000000000"

print("=== FIX SCHEMA collections.database_id ===\n")

conn = sqlite3.connect(SQLITE)
conn.execute("PRAGMA foreign_keys = OFF")

# Ver schema actual
schema = conn.execute("SELECT sql FROM sqlite_master WHERE name='collections'").fetchone()
print("Schema actual:")
print(schema[0])
print()

# Contar filas actuales
n_rows = conn.execute("SELECT COUNT(*) FROM collections").fetchone()[0]
print(f"Filas actuales en collections: {n_rows}")

# Pasos SQLite para recrear con DEFAULT en database_id:
# 1. Crear tabla nueva con la columna correcta
# 2. Copiar datos
# 3. Renombrar

conn.execute("BEGIN")

# Tabla temporal con database_id DEFAULT
conn.execute(f"""
CREATE TABLE collections_v2 (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    dimension INTEGER,
    database_id TEXT NOT NULL DEFAULT '{DEFAULT_DB_ID}'
        REFERENCES databases(id) ON DELETE CASCADE,
    config_json_str TEXT,
    schema_str TEXT,
    topic TEXT NOT NULL DEFAULT '',
    UNIQUE (name, database_id)
)
""")
print("Tabla collections_v2 creada")

# Copiar datos si los hay
if n_rows > 0:
    # Asegurar que database_id tenga valor para las filas existentes
    conn.execute(f"""
        INSERT INTO collections_v2
        SELECT
            id, name, dimension,
            COALESCE(database_id, '{DEFAULT_DB_ID}'),
            config_json_str, schema_str,
            COALESCE(topic, '')
        FROM collections
    """)
    print(f"Copiadas {n_rows} filas")

# Borrar tabla original y renombrar
conn.execute("DROP TABLE collections")
conn.execute("ALTER TABLE collections_v2 RENAME TO collections")

conn.execute("COMMIT")
conn.execute("PRAGMA foreign_keys = ON")

# Verificar schema final
schema2 = conn.execute("SELECT sql FROM sqlite_master WHERE name='collections'").fetchone()
print("\nSchema NUEVO:")
print(schema2[0])

conn.close()
print("\n[OK] Schema arreglado. Ahora create_collection deberia funcionar.")
