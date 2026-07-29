"""
prueba_recuperacion.py
======================
Diagnóstico y prueba de recuperación ChromaDB con filtros por tipo.

Ejecutar:
    python embeddings/prueba_recuperacion.py
"""

import os
import sys
import json

os.environ["PYTHONUTF8"] = "1"
sys.stdout.reconfigure(encoding="utf-8")

from collections import Counter

import chromadb
from dotenv import load_dotenv
from openai import OpenAI


load_dotenv()


# ---------------------------------------------------------------------------
# CONFIGURACIÓN
# ---------------------------------------------------------------------------

CHROMA_DIR = "./chroma_db2"
COLLECTION_NAME = "jaen_conocimiento"

URL_ALEMANIA = os.getenv("URL_ALEMANIA")
TOKEN = os.getenv("TOKEN")

MODEL_EMB = "alias-qwen3-8b-embeddings"


# ---------------------------------------------------------------------------
# UTILIDADES
# ---------------------------------------------------------------------------

def separador(titulo="", ancho=60):

    if titulo:
        lado = (ancho - len(titulo) - 2) // 2
        print("\n" + "═" * lado + f" {titulo} " + "═" * lado)
    else:
        print("\n" + "─" * ancho)



# ---------------------------------------------------------------------------
# DETECCIÓN AUTOMÁTICA DEL TIPO DE CONSULTA
# ---------------------------------------------------------------------------

def detectar_tipo_consulta(query):

    q = query.lower()


    restaurantes = [
        "restaurante",
        "comer",
        "comida",
        "cenar",
        "cena",
        "almuerzo",
        "tapas",
        "bar",
        "gastronomía",
        "cocina",
        "menú"
    ]


    hoteles = [
        "hotel",
        "alojamiento",
        "dormir",
        "hospedar",
        "habitación",
        "apartamento"
    ]


    lugares = [
        "catedral",
        "castillo",
        "museo",
        "iglesia",
        "palacio",
        "monumento",
        "visitar",
        "visita",
        "turismo",
        "lugar",
        "ver",
        "hacer",
        "qué hacer"
    ]


    if any(p in q for p in restaurantes):
        return {"tipo": "restaurante"}


    if any(p in q for p in hoteles):
        return {"tipo": "hotel"}


    if any(p in q for p in lugares):
        return {"tipo": "lugar"}


    return None



# ---------------------------------------------------------------------------
# RESUMEN GENERAL
# ---------------------------------------------------------------------------

def resumen_general(col):

    separador("RESUMEN GENERAL")


    total = col.count()

    print(
        f"  Total de chunks indexados : {total}"
    )


    datos = col.get(
        limit=total,
        include=[
            "metadatas",
            "documents"
        ]
    )


    return (
        datos["metadatas"],
        datos["documents"],
        datos["ids"]
    )



# ---------------------------------------------------------------------------
# DISTRIBUCIÓN POR TIPO
# ---------------------------------------------------------------------------

def distribucion_tipos(metas):

    separador("DISTRIBUCIÓN POR TIPO")


    tipos = Counter(
        m.get("tipo", "sin_tipo")
        for m in metas
    )


    for tipo, cantidad in tipos.most_common():

        barra = "█" * (cantidad // 2)

        print(
            f"  {tipo:<15} "
            f"{cantidad:>4} chunks  "
            f"{barra}"
        )



# ---------------------------------------------------------------------------
# COORDENADAS
# ---------------------------------------------------------------------------

def analisis_coordenadas(metas):

    separador("COORDENADAS")


    con_coords = sum(
        1 for m in metas
        if m.get("latitud")
    )


    sin_coords = len(metas) - con_coords


    print(
        f"  Con coordenadas  : {con_coords}"
    )

    print(
        f"  Sin coordenadas  : {sin_coords}"
    )


    lats = [
        m["latitud"]
        for m in metas
        if m.get("latitud")
    ]


    lons = [
        m["longitud"]
        for m in metas
        if m.get("longitud")
    ]


    if lats:

        print(
            f"\n  Latitud  min:{min(lats):.4f} "
            f"max:{max(lats):.4f}"
        )

        print(
            f"  Longitud min:{min(lons):.4f} "
            f"max:{max(lons):.4f}"
        )



# ---------------------------------------------------------------------------
# ENTIDADES
# ---------------------------------------------------------------------------

def listado_entidades(metas):

    separador("ENTIDADES INDEXADAS")


    entidades = {}


    for m in metas:

        tipo = m.get("tipo")

        nombre = m.get(
            "nombre_entidad"
        )


        if nombre:

            entidades.setdefault(
                tipo,
                []
            )


            if nombre not in entidades[tipo]:

                entidades[tipo].append(nombre)



    for tipo, nombres in sorted(entidades.items()):

        print(
            f"\n [{tipo.upper()}] "
            f"{len(nombres)} entidades"
        )


        for n in sorted(nombres):

            print(
                f"   · {n}"
            )



# ---------------------------------------------------------------------------
# EJEMPLOS DE DOCUMENTOS
# ---------------------------------------------------------------------------

def muestra_chunks(metas, docs, ids, cantidad=10):

    separador(
        f"EJEMPLO DE {cantidad} CHUNKS"
    )


    for i in range(min(cantidad, len(docs))):

        print(
            f"\nChunk {ids[i]}"
        )


        print(
            json.dumps(
                metas[i],
                ensure_ascii=False
            )
        )


        print(
            docs[i][:150]
            .replace("\n"," ")
            + "..."
        )



# ---------------------------------------------------------------------------
# RECUPERACIÓN CON FILTRO
# ---------------------------------------------------------------------------

def prueba_recuperacion(col, query):


    separador(
        "PRUEBA DE RECUPERACIÓN"
    )


    print(
        f' Query: "{query}"'
    )


    filtro = detectar_tipo_consulta(query)


    if filtro:

        print(
            f" Filtro aplicado: {filtro}"
        )

    else:

        print(
            " Filtro aplicado: ninguno"
        )



    cliente = OpenAI(
        base_url=URL_ALEMANIA,
        api_key=TOKEN
    )


    print(
        " Generando embedding...",
        end=""
    )


    respuesta = cliente.embeddings.create(
        model=MODEL_EMB,
        input=[query]
    )


    embedding = respuesta.data[0].embedding


    print(
        f" OK dimensión={len(embedding)}"
    )



    parametros = {

        "query_embeddings": [
            embedding
        ],

        "n_results": 5,

        "include": [
            "documents",
            "metadatas",
            "distances"
        ]
    }



    if filtro:

        parametros["where"] = filtro



    resultados = col.query(
        **parametros
    )



    print(
        "\n Resultados:\n"
    )


    for i, (doc, meta, dist) in enumerate(
        zip(
            resultados["documents"][0],
            resultados["metadatas"][0],
            resultados["distances"][0]
        )
    ):


        similitud = 1 - dist


        print(
            f"[{i+1}] "
            f"similitud={similitud:.4f}"
        )


        print(
            " tipo=",
            meta.get("tipo")
        )


        print(
            " entidad=",
            meta.get(
                "nombre_entidad"
            )
        )


        print(
            " texto:",
            doc[:200]
            .replace("\n"," ")
        )


        print()



# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------

def main():

    print(
        "\nDiagnóstico Jaén RAG"
    )


    cliente = chromadb.PersistentClient(
        path=CHROMA_DIR
    )


    col = cliente.get_collection(
        name=COLLECTION_NAME
    )



    metas, docs, ids = resumen_general(col)


    distribucion_tipos(metas)

    analisis_coordenadas(metas)

    listado_entidades(metas)

    muestra_chunks(
        metas,
        docs,
        ids,
        10
    )



    separador()


    respuesta = input(
        "\n¿Quieres probar una consulta? (s/n): "
    )


    if respuesta.lower() == "s":

        query = input(
            "Consulta: "
        )


        if query.strip():

            prueba_recuperacion(
                col,
                query
            )


    print(
        "\nDiagnóstico terminado."
    )



if __name__ == "__main__":

    main()