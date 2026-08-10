"""
evaluacion/baseline_rag.py
===========================
RAG ingenuo de un solo paso: el término de comparación del sistema multiagente.

QUÉ HACE
---------
Lo mínimo que se entiende por RAG: convierte la pregunta en un vector, pide a
ChromaDB los cinco chunks más parecidos y se los pasa a un modelo con un prompt
genérico de asistente turístico. Una sola llamada, sin clasificar la intención,
sin filtrar por tipo de entidad, sin ordenar por distancia y sin validar nada
de lo que sale.

QUÉ COMPARTE CON EL SISTEMA COMPLETO
-------------------------------------
La colección de ChromaDB, el modelo de embeddings y el modelo de chat, que sale
de `config` igual que en los agentes. Si se cambia el modelo con
`usar_modelo_chat()`, cambia para los dos. Así, cuando los resultados difieren,
la diferencia está en la arquitectura y no en el material con el que trabaja
cada una.

POR QUÉ ES UNA COMPARACIÓN JUSTA
---------------------------------
Recibe exactamente el mismo mensaje del turista y tiene acceso a la misma base
de conocimiento. Lo que no tiene es el andamiaje: enrutado, punto de
referencia, orden por distancia, esquema de salida y validador. En las
preguntas informativas se espera un empate —ahí el nodo `knowledge` es
justamente esto— y hay que reportarlo como tal. La diferencia debería
aparecer en las otras dos intenciones.
"""

import logging
import time

from config import crear_llm_chat
from services.motor_busqueda_geo import _get_coleccion, get_embedding

logger = logging.getLogger(__name__)

# Chunks que se le pasan al modelo. Es el mismo número que usa el nodo
# 'knowledge' del sistema completo (_TOP_N_CHUNKS = 5), para que la diferencia
# entre ambos no venga de cuánto contexto ve cada uno.
TOP_K: int = 5

# Candidatos que se le piden a ChromaDB antes de quedarse con los cinco. Es la
# misma cifra que usa el sistema completo y por el mismo motivo: con el
# 'search_ef' = 10 que trae ChromaDB 0.4.14, pedir cinco explora tan poco que
# el resultado cambia de una ejecución a otra (medido en
# 'knowledge_agent'). Recortar a cinco un pool ancho sigue siendo búsqueda
# vectorial pura; lo que cambia es que ahora encuentra de verdad los cinco más
# parecidos. Ponerle el pool estrecho al término de comparación lo dejaría
# perdiendo por un defecto de configuración y no por su arquitectura.
POOL_CANDIDATOS: int = 150

# Tope de salida. Más alto que el de un turno normal porque a este baseline
# también se le piden itinerarios y los escribe en prosa, que ocupa más que el
# JSON del planificador. Se queda por debajo de 2500, que es donde el
# despliegue empieza a rechazar la petición (ver 'itinerary_agent').
MAX_TOKENS: int = 2000

_SYSTEM_PROMPT_BASELINE = """Eres un asistente turístico de la ciudad de Jaén, España.

Responde a la pregunta del usuario usando la información del CONTEXTO. Si el contexto no basta, dilo con naturalidad en vez de inventar datos.

Responde en español.

CONTEXTO:
{contexto}"""


def _formatear_contexto(documentos: list[str], metadatos: list[dict]) -> str:
    """
    Compone el bloque de contexto que ve el modelo.

    Parámetros
    ----------
    documentos : list[str]
        Textos de los chunks, en el orden en que los devolvió ChromaDB.
    metadatos : list[dict]
        Metadatos de esos mismos chunks.

    Retorna
    -------
    str
        Los fragmentos numerados, con el nombre de la entidad de cada uno.
    """
    if not documentos:
        return "No se ha encontrado información relevante."

    bloques = []
    for i, (texto, meta) in enumerate(zip(documentos, metadatos), start=1):
        nombre = (meta or {}).get("nombre_entidad", "desconocido")
        bloques.append(f"[Fragmento {i} — {nombre}]\n{texto}")
    return "\n\n".join(bloques)


def recuperar(pregunta: str, top_k: int = TOP_K) -> tuple[list[str], list[dict]]:
    """
    Recupera los chunks más parecidos a la pregunta.

    Sin filtro por tipo y sin deduplicar: es la búsqueda vectorial tal cual,
    que es de lo que trata este término de comparación.

    Parámetros
    ----------
    pregunta : str
        Mensaje del turista.
    top_k : int, opcional
        Número de chunks a recuperar.

    Retorna
    -------
    tuple[list[str], list[dict]]
        Textos y metadatos de los chunks, ordenados por similitud.
    """
    coleccion = _get_coleccion()
    resultado = coleccion.query(
        query_embeddings = [get_embedding(pregunta)],
        n_results        = max(POOL_CANDIDATOS, top_k),
        include          = ["documents", "metadatas"],
    )
    return resultado["documents"][0][:top_k], resultado["metadatas"][0][:top_k]


def responder(pregunta: str) -> dict:
    """
    Contesta una pregunta con el RAG de un solo paso.

    Parámetros
    ----------
    pregunta : str
        Mensaje del turista.

    Retorna
    -------
    dict
        {'respuesta', 'chunks', 'entidades_contexto', 'latencia', 'error'}.
        'error' es None cuando el turno salió bien; si no, trae el motivo y
        'respuesta' queda vacía. La evaluación cuenta los errores aparte en
        lugar de puntuarlos como respuestas malas.
    """
    inicio = time.time()

    try:
        documentos, metadatos = recuperar(pregunta)
    except Exception as exc:
        logger.error("[Baseline] Error al recuperar: %s", exc)
        return {
            "respuesta":          "",
            "chunks":             [],
            "entidades_contexto": [],
            "latencia":           time.time() - inicio,
            "error":              f"recuperacion: {exc}",
        }

    llm = crear_llm_chat(
        temperature = 0.2,
        max_tokens  = MAX_TOKENS,
        timeout     = 120,
    )

    mensajes = [
        {"role": "system", "content": _SYSTEM_PROMPT_BASELINE.format(
            contexto=_formatear_contexto(documentos, metadatos),
        )},
        {"role": "user", "content": pregunta},
    ]

    try:
        respuesta = llm.invoke(mensajes).content
        error     = None
    except Exception as exc:
        logger.error("[Baseline] Error al invocar el modelo: %s", exc)
        respuesta = ""
        error     = f"generacion: {exc}"

    return {
        "respuesta":          respuesta,
        "chunks":             documentos,
        "entidades_contexto": [(m or {}).get("nombre_entidad", "") for m in metadatos],
        "latencia":           time.time() - inicio,
        "error":              error,
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    for prueba in ("¿Dónde puedo comer cerca del Parque del Bulevar?",
                   "Planifícame un día en Jaén"):
        salida = responder(prueba)
        print("=" * 70)
        print(prueba, f"({salida['latencia']:.1f} s)")
        print("-" * 70)
        print(salida["error"] or salida["respuesta"])
