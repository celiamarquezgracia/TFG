
import os
from dotenv import load_dotenv
import json
import asyncio
import chromadb
from openai import AsyncOpenAI

load_dotenv()
# --- CONFIGURACIÓN ---
UJA_URL = os.getenv('URL_UJA')
MODEL_EMB = "Qwen3-Embedding-0.6B"
JSON_CHUNKS = "base_conocimiento_chunks.json"

client_uja = AsyncOpenAI(base_url=UJA_URL, api_key=os.getenv('TOKEN_UJA'))

# 1. Creamos el cliente de ChromaDB (se guardará en la carpeta actual)
chroma_client = chromadb.PersistentClient(path="./db_jaen")

# 2. Definimos la función de embedding personalizada para Chroma
class UJAEmbeddingFunction:
    async def __call__(self, input_texts):
        embeddings = []
        for text in input_texts:
            response = await client_uja.embeddings.create(
                input=[text],
                model=MODEL_EMB
            )
            embeddings.append(response.data[0].embedding)
            await asyncio.sleep(1.0) # Tu limitador de velocidad
        return embeddings

async def indexar_base_datos():
    # Cargar tus chunks limpios
    with open(JSON_CHUNKS, 'r', encoding='utf-8') as f:
        chunks_maestros = json.load(f)

    # Creamos la colección
    # Si ya existe, la borramos para empezar de cero (opcional)
    try:
        chroma_client.delete_collection("jaen_info")
    except:
        pass
    
    collection = chroma_client.create_collection(name="jaen_info")

    print(f"Iniciando indexación de {len(chunks_maestros)} chunks...")

    for item in chunks_maestros:
        content = item['contenido']
        chunk_id = str(item['id'])
        
        # Obtenemos el embedding de la UJA
        # (Lo hacemos manual aquí para controlar el sleep fácilmente)
        response = await client_uja.embeddings.create(
            input=[content],
            model=MODEL_EMB
        )
        vector = response.data[0].embedding
        
        # Guardamos en ChromaDB
        collection.add(
            embeddings=[vector],
            documents=[content],
            ids=[chunk_id],
            metadatas=[{"source": "guia_jaen_eval"}]
        )
        
        print(f"Chunk {chunk_id} indexado.")
        await asyncio.sleep(1.0)

    print("\n¡Base de datos lista y guardada en ./db_jaen!")

if __name__ == "__main__":
    asyncio.run(indexar_base_datos())