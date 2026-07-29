"""
diagnostico_chroma.py
======================
Muestra los valores reales de metadatos almacenados en ChromaDB.
Ejecutar desde la raiz del proyecto:
  python diagnostico_chroma.py
"""
import sqlite3
import os
import sys
from collections import Counter

try:
    import chromadb
except ImportError:
    print("ERROR: chromadb no esta instalado.")
    sys.exit(1)

CHROMA_DIR = "./chroma_db2"
COLLECTION_NAME = "jaen_conocimiento"

# Parche de compatibilidad de columna topic
def _asegurar_columna_topic(chroma_dir):
    sqlite_path = os.path.join(chroma_dir, "chroma.sqlite3")
    if not os.path.exists(sqlite_path):
        return
    conn = sqlite3.connect(sqlite_path)
    for tabla, sql in [
        ("collections", "ALTER TABLE collections ADD COLUMN topic TEXT NOT NULL DEFAULT ''"),
        ("segments",    "ALTER TABLE segments    ADD COLUMN topic TEXT DEFAULT ''"),
    ]:
        try:
            conn.execute(sql)
        except sqlite3.OperationalError:
            pass
    conn.commit()
    conn.close()

_asegurar_columna_topic(CHROMA_DIR)

# Conectar a ChromaDB
try:
    client    = chromadb.PersistentClient(path=CHROMA_DIR)
    coleccion = client.get_collection(name=COLLECTION_NAME)
except Exception as e:
    print(f"ERROR al conectar con ChromaDB: {e}")
    sys.exit(1)

print(f"[OK] Coleccion '{COLLECTION_NAME}' encontrada.")
print(f"     Total de documentos indexados: {coleccion.count()}\n")

# Obtener todos los metadatos
resultados = coleccion.get(include=["metadatas"])
metadatos  = resultados.get("metadatas", [])

if not metadatos:
    print("AVISO: La coleccion esta vacia o no tiene metadatos.")
    sys.exit(0)

# 1. Valores unicos del campo 'tipo'
tipos_raw    = [m.get("tipo", "<sin tipo>") for m in metadatos]
conteo_tipos = Counter(tipos_raw)
print("=" * 55)
print("CAMPO 'tipo' -- valores unicos y conteo:")
print("=" * 55)
for valor, count in sorted(conteo_tipos.items(), key=lambda x: -x[1]):
    print(f"  repr={repr(valor)}  ->  {count} documentos")

# 2. Claves de metadatos disponibles
todas_las_claves = set()
for m in metadatos:
    todas_las_claves.update(m.keys())
print(f"\n{'=' * 55}")
print(f"CLAVES DE METADATOS disponibles: {sorted(todas_las_claves)}")

# 3. Muestra de 3 documentos por tipo
print(f"\n{'=' * 55}")
print("MUESTRA DE DOCUMENTOS POR TIPO (3 primeros de cada uno):")
print("=" * 55)
muestras_por_tipo: dict = {}
for m in metadatos:
    t = m.get("tipo", "<sin tipo>")
    if t not in muestras_por_tipo:
        muestras_por_tipo[t] = []
    if len(muestras_por_tipo[t]) < 3:
        muestras_por_tipo[t].append(m)

for tipo, muestras in sorted(muestras_por_tipo.items()):
    print(f"\n  [ tipo = {repr(tipo)} ]")
    for i, m in enumerate(muestras, 1):
        nombre = m.get("nombre_entidad", "<sin nombre>")
        lat    = m.get("latitud",  "N/A")
        lon    = m.get("longitud", "N/A")
        precio = m.get("rango_precio", "N/A")
        print(f"    {i}. nombre={repr(nombre)} | lat={lat} | lon={lon} | rango_precio={precio}")

# 4. Comprobar si hay documentos SIN latitud/longitud
sin_coords = [m for m in metadatos if m.get("latitud") is None or m.get("longitud") is None]
print(f"\n{'=' * 55}")
print(f"Documentos SIN coordenadas (lat/lon): {len(sin_coords)} de {len(metadatos)}")
if sin_coords:
    print("  Ejemplos (max 5):")
    for m in sin_coords[:5]:
        print(f"    - nombre={repr(m.get('nombre_entidad', '?'))} (tipo={repr(m.get('tipo', '?'))})")

print(f"\n{'=' * 55}")
print("Diagnostico completado.")
