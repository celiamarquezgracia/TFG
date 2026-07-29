"""
test_busqueda.py
Prueba directa de buscar_por_cercania para ver si hay errores.
Ejecutar: python test_busqueda.py
"""
import sys
import os
sys.stdout.reconfigure(encoding='utf-8')

from dotenv import load_dotenv
load_dotenv()

print("=== TEST DIRECTO DE buscar_por_cercania ===")
print()

# 1. Test del motor de busqueda
try:
    from services.motor_busqueda_geo import buscar_por_cercania, get_embedding, CHROMA_DIR, COLLECTION_NAME
    print("[OK] motor_busqueda_geo importado correctamente")
except Exception as e:
    print(f"[ERROR] Import fallido: {e}")
    sys.exit(1)

# 2. Test del embedding
print()
print("--- Test embedding ---")
try:
    emb = get_embedding("restaurante barato en jaen")
    print(f"[OK] Embedding generado. Dimension: {len(emb)}")
except Exception as e:
    print(f"[ERROR] get_embedding fallo: {e}")
    sys.exit(1)

# 3. Test de ChromaDB directo
print()
print("--- Test ChromaDB directo ---")
try:
    import chromadb
    import sqlite3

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
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    col = client.get_collection(name=COLLECTION_NAME)
    print(f"[OK] Coleccion '{COLLECTION_NAME}' accesible. Docs: {col.count()}")

    # Query directa con formato simple (como el codigo antiguo)
    emb_q = get_embedding("restaurante")
    res_simple = col.query(
        query_embeddings=[emb_q],
        n_results=5,
        where={"tipo": "restaurante"},
        include=["documents", "metadatas", "distances"],
    )
    print(f"[OK] Query con where simple: {len(res_simple['documents'][0])} resultados")
    for doc, meta, dist in zip(res_simple['documents'][0], res_simple['metadatas'][0], res_simple['distances'][0]):
        print(f"  - {meta.get('nombre_entidad','?')} | dist={dist:.4f} | sim={1-dist:.4f}")

except Exception as e:
    print(f"[ERROR] ChromaDB directo fallo: {e}")
    import traceback
    traceback.print_exc()

# 4. Test de buscar_por_cercania con umbral=0.0
print()
print("--- Test buscar_por_cercania(umbral=0.0) ---")
try:
    resultados = buscar_por_cercania(
        query_texto      = "restaurante barato",
        lat_origen       = 37.765,
        lon_origen       = -3.790,
        tipo_entidad     = "restaurante",
        top_n            = 5,
        modo             = "geografico",
        umbral_similitud = 0.0,
    )
    print(f"[OK] Resultados: {len(resultados)}")
    for r in resultados:
        print(f"  - {r['nombre']} | dist_km={r['distancia_km']} | sim={r.get('similitud','?')}")
except Exception as e:
    print(f"[ERROR] buscar_por_cercania fallo: {e}")
    import traceback
    traceback.print_exc()

print()
print("=== FIN DEL TEST ===")
