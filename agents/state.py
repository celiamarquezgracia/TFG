"""
agents/state.py
===============
Definición del estado compartido del grafo de agentes LangGraph.

El 'AgentState' es la memoria central del sistema multi-agente. Actúa
como una pizarra (blackboard) que todos los nodos del grafo pueden leer
y modificar. Cada nodo recibe el estado completo, realiza su trabajo
y devuelve únicamente los campos que ha actualizado.

Diseño del estado:
------------------
  - 'messages'            : historial de conversación (acumulativo).
  - 'intencion_detectada' : tipo de petición identificada por el router.
  - 'destino'             : ciudad principal del viaje (por defecto Jaén).
  - 'ubicacion_actual'    : coordenadas del último punto visitado o del
                            centro de la ciudad como punto de partida.
  - 'itinerario_actual'   : plan de viaje estructurado por días que el
                            agente planificador va completando de forma
                            incremental a lo largo de la conversación.
  - 'contexto_recuperado' : fragmentos de texto (chunks) devueltos por el
                            motor de recuperación geo-semántica (ChromaDB),
                            que sirven de base de conocimiento local para
                            que los agentes generen respuestas fundamentadas.
  - 'candidatos_itinerario': las mismas entidades recuperadas por el
                            planificador pero en forma estructurada
                            ({nombre, tipo, texto}). El validador las usa para
                            COMPLETAR los días que el LLM deja a medias: el
                            modelo solo aprovecha 2 de los 15 lugares que se
                            le ofrecen, así que sin esto un plan de 3 días
                            acababa con días de una sola visita.

"""

from typing import Annotated

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages
from typing_extensions import TypedDict


class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    intencion_detectada: str
    destino: str
    ubicacion_actual: dict
    itinerario_actual: dict
    contexto_recuperado: list[str]
    candidatos_itinerario: list[dict]


def estado_inicial():
    return {
        "messages":             [],
        "intencion_detectada":  "",
        "destino":              "Jaén",
        "ubicacion_actual":     {
            "lat": 37.765,   # Plaza de Santa María — centro histórico de Jaén
            "lon": -3.790,
        },
        "itinerario_actual":    {
            "destino": "Jaén",
            "dias":    {},
        },
        "contexto_recuperado":  [],
        "candidatos_itinerario": [],
    }