"""
agents/graph.py
================
Ensamblaje y compilación del grafo de agentes LangGraph.

Este módulo es el punto central de la arquitectura multi-agente del
sistema. Define el flujo de control completo del asistente turístico,
conectando los cuatro nodos especializados mediante bordes directos y
bordes condicionales basados en la intención detectada.

Topología del grafo:
--------------------

                     ┌─────────────────────────────────────────────┐
                     │                                             │
    [START] ──► [router / agente_conversacional]                   │
                     │                                             │
          ┌──────────┼──────────┬────────────────┐                │
          │          │          │                │                 │
          ▼          ▼          ▼                ▼                 │
        [END]  [knowledge]    [geo]        [itinerary]            │
               (RAG libre)  (cercanía)   (planificador)           │
                     │          │                │                 │
                     └──────────┴────────────────┘                │
                                │                                  │
                               [END] ◄────────────────────────────┘

Semántica de las rutas:
-----------------------
  "conversacion"          → END      El nodo router responde directamente.
  "pregunta_libre"        → knowledge Consulta RAG sobre historia y cultura.
  "recomendacion_geo"     → geo       Búsqueda de sitios cercanos al turista.
  "planificar_itinerario" → itinerary Generación/edición del plan de viaje.

Dependencias:
-------------
  - langgraph >= 0.1.0
  - agents.state                (AgentState)
  - agents.conversational_agent (agente_conversacional)
  - agents.knowledge_agent      (agente_knowledge)
  - agents.geo_agent            (agente_geo)
  - agents.itinerary_agent      (agente_itinerario)
"""

import logging

from langgraph.graph import END, StateGraph

from agents.conversational_agent import agente_conversacional
from agents.geo_agent import agente_geo
from agents.itinerary_agent import agente_itinerario
from agents.knowledge_agent import agente_knowledge
from agents.validator_agent import agente_validador
from agents.state import AgentState

logger = logging.getLogger(__name__)

_NODO_ROUTER = "router"
_NODO_KNOWLEDGE = "knowledge"
_NODO_GEO = "geo"
_NODO_ITINERARY = "itinerary"
_NODO_VALIDATOR = "validator"


# destino del siguiente nodo a ejecutar
def enrutar_intencion(state):
    intencion = state.get("intencion_detectada", "conversacion")

    logger.debug("[Graph] Enrutando intención: '%s'", intencion)

    rutas = {
        "conversacion":          END,
        "pregunta_libre":        _NODO_KNOWLEDGE,
        "recomendacion_geo":     _NODO_GEO,
        "planificar_itinerario": _NODO_ITINERARY,
    }

    destino = rutas.get(intencion, END)

    if intencion not in rutas:
        logger.warning(
            "[Graph] Intención desconocida '%s'. Redirigiendo a END.", intencion
        )

    return destino


def _construir_grafo():
    workflow = StateGraph(AgentState)

    workflow.add_node(_NODO_ROUTER,    agente_conversacional)
    workflow.add_node(_NODO_KNOWLEDGE, agente_knowledge)
    workflow.add_node(_NODO_GEO,       agente_geo)
    workflow.add_node(_NODO_ITINERARY, agente_itinerario)
    workflow.add_node(_NODO_VALIDATOR, agente_validador)

    workflow.set_entry_point(_NODO_ROUTER)

    workflow.add_conditional_edges(
        source   = _NODO_ROUTER,
        path     = enrutar_intencion,
        path_map = {
            END:                   END,
            _NODO_KNOWLEDGE:       _NODO_KNOWLEDGE,
            _NODO_GEO:             _NODO_GEO,
            _NODO_ITINERARY:       _NODO_ITINERARY,
        },
    )

    workflow.add_edge(_NODO_KNOWLEDGE, END)
    workflow.add_edge(_NODO_GEO,       END)
    workflow.add_edge(_NODO_ITINERARY, _NODO_VALIDATOR)
    workflow.add_edge(_NODO_VALIDATOR, END)

    return workflow


app = _construir_grafo().compile()

logger.info(
    "[Graph] Grafo compilado correctamente. Nodos: %s.",
    [_NODO_ROUTER, _NODO_KNOWLEDGE, _NODO_GEO, _NODO_ITINERARY, _NODO_VALIDATOR],
)
