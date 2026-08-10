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
  - 'ubicacion_actual'    : punto de referencia desde el que se miden las
                            distancias. Además de 'lat' y 'lon' lleva el
                            'nombre' con que enseñárselo al turista y el
                            'origen' ('defecto' o 'mensaje'). Lo escribe el
                            agente geo en cada turno: hasta entonces era un
                            campo de solo lectura que nadie actualizaba, y
                            "cerca del Parque del Bulevar" acababa midiendo
                            distancias desde la Catedral.
  - 'itinerario_actual'   : plan de viaje estructurado por días que el
                            agente planificador va completando de forma
                            incremental a lo largo de la conversación.
  - 'contexto_recuperado' : fragmentos de texto (chunks) devueltos por el
                            motor de recuperación geo-semántica (ChromaDB),
                            que sirven de base de conocimiento local para
                            que los agentes generen respuestas fundamentadas.
  - 'ultimo_tipo_geo'     : tipo de sitio de la última búsqueda geo
                            ('lugar', 'restaurante' u 'hotel'). Los mensajes
                            de seguimiento ("dime otros", "Conde duque") no
                            dicen qué se busca, y darlos por 'lugar' hacía
                            que se recuperaran monumentos y el modelo se
                            inventara los restaurantes que le faltaban.
  - 'ultima_consulta_geo' : texto de la última consulta con contenido, para
                            reutilizarlo como embedding cuando el mensaje
                            nuevo no describe nada ("dime otros").
  - 'sitios_recomendados' : claves canónicas de lo ya enseñado en esta
                            tanda. Permite que "dame otros" devuelva otros
                            de verdad, en vez de repetir los mismos cinco y
                            obligar al modelo a inventar.
  - 'correcciones_validador': lo que el validador ha tenido que arreglar en
                            el último plan, en frases sueltas ("2 comidas
                            reducidas a 1", "visitas reordenadas"). El nodo ya
                            las reunía para el log; se guardan en el estado
                            porque son la medida directa de cuánto compensa la
                            arquitectura al modelo, y la evaluación las cuenta
                            por modelo.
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
    ultimo_tipo_geo: str
    ultima_consulta_geo: str
    sitios_recomendados: list[str]
    correcciones_validador: list[str]


def estado_inicial():
    return {
        "messages":             [],
        "intencion_detectada":  "",
        "destino":              "Jaén",
        "ubicacion_actual":     {
            "lat":    37.765,   # Plaza de Santa María — centro histórico
            "lon":    -3.790,
            "nombre": "el centro histórico (entorno de la Catedral y la Plaza de Santa María)",
            # 'defecto' mientras nadie diga desde dónde busca; el agente geo lo
            # pone en 'mensaje' cuando el turista nombra una zona. Se guarda
            # porque cambia lo que hay que contarle: con 'defecto' hay que
            # avisarle de que se ha supuesto el centro, y con 'mensaje' no.
            "origen": "defecto",
        },
        "itinerario_actual":    {
            "destino": "Jaén",
            "dias":    {},
        },
        "contexto_recuperado":  [],
        "candidatos_itinerario": [],
        "ultimo_tipo_geo":      "",
        "ultima_consulta_geo":  "",
        "sitios_recomendados":  [],
        "correcciones_validador": [],
    }