import asyncio
import json
import chromadb
import os
from openai import AsyncOpenAI
from dotenv import load_dotenv

load_dotenv()

URL = os.getenv('URL_ALEMANIA')
TOKEN = os.getenv('TOKEN')
MODEL_EMB = "alias-qwen3-8b-embeddings"

client = AsyncOpenAI(
            base_url=URL,
            api_key=TOKEN,
            timeout=300.0 
        )

# Inicializamos la base de datos unificada
chroma_client = chromadb.PersistentClient(path="./db_jaen_estructurada")
try:
    chroma_client.delete_collection(name="planificador_jaen")
except:
    pass
collection = chroma_client.create_collection(name="planificador_jaen")

def limpiar_lista(lista):
    """Convierte listas de metadatos en un string plano separado por comas para ChromaDB."""
    if isinstance(lista, list):
        return ", ".join([str(x) for x in lista if x])
    return "N/A"

async def cargar_y_procesar_datos():
    # Diccionario central para el control y fusión de duplicados
    repositorio_unico = {}

    # ==========================================
    # 1. PROCESAR LUGARES Y MONUMENTOS
    # ==========================================
    print("Cargando lugares.json...")
    if os.path.exists("lugares.json"):
        with open("lugares.json", "r", encoding="utf-8") as f:
            lugares = json.load(f)
            for item in lugares:
                nombre = item.get("titulo", "").strip()
                if not nombre: continue
                
                # Deduplicación inteligente: priorizar entradas con coordenadas válidas
                nombre_norm = nombre.lower()
                lat = item.get("coordenadas", {}).get("latitud")
                
                if nombre_norm in repositorio_unico:
                    lat_existente = repositorio_unico[nombre_norm][0].get("coordenadas", {}).get("latitud")
                    if lat is not None and lat_existente is None:
                        repositorio_unico[nombre_norm] = (item, "monumento")
                else:
                    repositorio_unico[nombre_norm] = (item, "monumento")

    # ==========================================
    # 2. PROCESAR HOTELES
    # ==========================================
    print("Cargando hoteles_jaen.json...")
    if os.path.exists("hoteles_jaen.json"):
        with open("hoteles_jaen.json", "r", encoding="utf-8") as f:
            hoteles = json.load(f)
            for item in hoteles:
                nombre = item.get("nombre", "").strip()
                if not nombre: continue
                # Guardamos o pisamos (la info de hotel suele venir unificada por su scraper)
                repositorio_unico[nombre.lower()] = (item, "alojamiento")

    # ==========================================
    # 3. PROCESAR RESTAURANTES
    # ==========================================
    print("Cargando restaurantes_jaen.json...")
    if os.path.exists("restaurantes_jaen.json"):
        with open("restaurantes_jaen.json", "r", encoding="utf-8") as f:
            restaurantes = json.load(f)
            for item in restaurantes:
                nombre = item.get("nombre", "").strip()
                if not nombre: continue
                repositorio_unico[nombre.lower()] = (item, "gastronomia")

    print(f"Control de duplicados finalizado. Total entidades únicas: {len(repositorio_unico)}")

    # ==========================================
    # 4. PREPARACIÓN DE LOTES PARA CHROMADB
    # ==========================================
    documents = []
    metadatas = []
    ids = []

    for idx, (nombre_norm, (data, tipo)) in enumerate(repositorio_unico.items()):  
        # Metadatos base comunes
        meta = {
            "nombre": data.get("titulo" if tipo == "monumento" else "nombre", ""),
            "tipo": tipo,
            "puntuacion": str(data.get("puntuacion", "N/A"))
        }

        # Extraer coordenadas de forma segura y aplanada
        lat = data.get("coordenadas", {}).get("latitud")
        lon = data.get("coordenadas", {}).get("longitud")
        if lat is not None and lon is not None:
            meta["latitud"] = float(lat)
            meta["longitud"] = float(lon)

        # Metadatos específicos según el tipo de entidad
        if tipo == "monumento":
            if data.get("horario") and data.get("horario") != "No disponible":
                meta["horario"] = data["horario"]
            if data.get("duracion"):
                meta["duracion"] = data["duracion"]
            if data.get("precio"):
                meta["precio"] = data["precio"]

        elif tipo == "alojamiento":
            meta["categoria"] = data.get("categoria", "N/A")
            meta["parking"] = data.get("parking", "No especificado")
            meta["servicios_propiedad"] = limpiar_lista(data.get("servicios_propiedad", []))
            meta["servicios_habitacion"] = limpiar_lista(data.get("servicios_habitacion", []))

        elif tipo == "gastronomia":
            meta["rango_precio"] = data.get("rango_precio", "N/A")
            meta["direccion"] = data.get("direccion", "N/A")
            meta["caracteristicas"] = limpiar_lista(data.get("caracteristicas", []))

        if tipo == "gastronomia":
            # Construimos un contexto sintético descriptivo para que el Embedding capte la intención
            texto_vectorizar = f"Restaurante {meta['nombre']} en Jaén. Dirección: {meta['direccion']}. Especialidades culinarias, servicios y características: {meta['caracteristicas']}"
        else:
            # Para alojamientos y monumentos mantenemos su descripción textual original
            texto_vectorizar = data.get("descripcion", "Sin descripción disponible.")
        
        documents.append(texto_vectorizar)


        metadatas.append(meta)
        ids.append(f"entidad_{idx}")

    # ==========================================
    # 5. INDEXACIÓN VECTORIAL EN LA UJA
    # ==========================================
    print("Solicitando Embeddings al servidor e inyectando en ChromaDB...")
    
    batch_size = 10
    for i in range(0, len(documents), batch_size):
        docs_batch = documents[i:i+batch_size]
        meta_batch = metadatas[i:i+batch_size]
        ids_batch = ids[i:i+batch_size]
        
        try:
            res_emb = await client.embeddings.create(input=docs_batch, model=MODEL_EMB)
            vectores_batch = [d.embedding for d in res_emb.data]
            
            collection.add(
                documents=docs_batch,
                embeddings=vectores_batch,
                metadatas=meta_batch,
                ids=ids_batch
            )
            print(f"   ✅ Progreso: {min(i + batch_size, len(documents))}/{len(documents)} entidades indexadas.")
        except Exception as e:
            print(f"   ❌ Error procesando el lote de {i} a {i+batch_size}: {e}")

    print("\nIndexación completa")

if __name__ == "__main__":
    asyncio.run(cargar_y_procesar_datos())