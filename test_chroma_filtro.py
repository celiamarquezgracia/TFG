"""
test_chroma_filtro.py - Prueba diferentes formatos del filtro where
"""
import sys, os
sys.stdout.reconfigure(encoding='utf-8')
from dotenv import load_dotenv
load_dotenv()

import chromadb
import sqlite3
from openai import OpenAI

CHROMA_DIR = "./chroma_db2"
COLLECTION_NAME = "jaen_conocimiento"
MODEL_EMB = "alias-qwen3-8b-embeddings"

def patch(d):
    p = os.path.join(d, "chroma.sqlite3")
    if not os.path.exists(p): return
    c = sqlite3.connect(p)
    for _, sql in [
        ("c", "ALTER TABLE collections ADD COLUMN topic TEXT NOT NULL DEFAULT ''"),
        ("s", "ALTER TABLE segments    ADD COLUMN topic TEXT DEFAULT ''"),
    ]:
        try: c.execute(sql)
        except: pass
    c.commit(); c.close()

patch(CHROMA_DIR)
client = chromadb.PersistentClient(path=CHROMA_DIR)
col = client.get_collection(name=COLLECTION_NAME)

oai = OpenAI(base_url=os.getenv("URL_ALEMANIA"), api_key=os.getenv("TOKEN"))
emb = oai.embeddings.create(model=MODEL_EMB, input=["restaurante"]).data[0].embedding

# Prueba 1: sin filtro
r = col.query(query_embeddings=[emb], n_results=3, include=["metadatas"])
print(f"Sin filtro: {len(r['documents'][0])} resultados")
for m in r['metadatas'][0]:
    print(f"  tipo={repr(m.get('tipo'))} nombre={repr(m.get('nombre_entidad','?')[:30])}")

# Prueba 2: where simple igualdad
try:
    r2 = col.query(query_embeddings=[emb], n_results=3,
                   where={"tipo": "restaurante"}, include=["metadatas"])
    print(f"\nwhere simple {{tipo: restaurante}}: {len(r2['documents'][0])} resultados")
except Exception as e:
    print(f"\nwhere simple ERROR: {e}")

# Prueba 3: $eq
try:
    r3 = col.query(query_embeddings=[emb], n_results=3,
                   where={"tipo": {"$eq": "restaurante"}}, include=["metadatas"])
    print(f"where $eq: {len(r3['documents'][0])} resultados")
except Exception as e:
    print(f"where $eq ERROR: {e}")

# Prueba 4: ver que tipos hay realmente (get sin filtro)
all_meta = col.get(include=["metadatas"])["metadatas"]
from collections import Counter
tipos = Counter(m.get("tipo","?") for m in all_meta)
print(f"\nTipos reales en BD: {dict(tipos)}")
print(f"Ejemplo tipo raw bytes: {repr(all_meta[0].get('tipo'))}")
