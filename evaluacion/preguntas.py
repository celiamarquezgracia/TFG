"""
evaluacion/preguntas.py
========================
Conjunto de preguntas etiquetadas para evaluar el sistema.

Son 40 preguntas, diez por cada intención que reconoce el router. El conjunto
es pequeño a propósito: cada pregunta se ejecuta contra dos arquitecturas y dos
modelos, así que cuarenta preguntas ya son ciento sesenta turnos completos, y
cada turno del planificador tarda unos veinte segundos.

DE DÓNDE SALEN
---------------
Las de 'pregunta_libre' están tomadas de `JSON/conjunto_evaluacion_final.json`,
el conjunto de 2.664 pares pregunta-chunk generado con Ollama sobre los propios
chunks indexados. Se filtraron las que preguntan por hechos, horarios o
características —no por sitios cercanos— y se eligieron diez con un muestreo de
semilla fija. Al venir del conjunto ya existente traen su chunk de referencia,
así que se sabe qué entidad debería aparecer en la respuesta.

Las otras treinta están escritas a mano, porque el conjunto generado no tiene
saludos, ni peticiones de itinerario, ni recomendaciones por cercanía: se
construyó pidiéndole preguntas a un modelo sobre cada chunk, y de un chunk no
sale "planifícame el sábado".

QUÉ LLEVA CADA UNA
-------------------
Además de la intención esperada, las preguntas traen lo que hace falta para
medir su respuesta sin un juez:

  - 'referencia' y 'tipo_esperado' en las geográficas, para comprobar desde
    dónde debería medir el sistema y qué clase de sitio debería devolver;
  - 'dias_esperados' en las de itinerario, para contar si el plan tiene los
    días que se pidieron;
  - 'entidades_esperadas' en las de pregunta libre, con el nombre de la entidad
    de cuyo chunk salió la pregunta.

Las conversacionales no llevan nada: lo único que se les mide es que el router
no las mande a un nodo que se pondría a recomendar.
"""

# ---------------------------------------------------------------------------
# Las cuatro intenciones, en el orden en que se muestran en la matriz
# ---------------------------------------------------------------------------

INTENCIONES: tuple[str, ...] = (
    "conversacion",
    "pregunta_libre",
    "recomendacion_geo",
    "planificar_itinerario",
)


# ---------------------------------------------------------------------------
# Conversación
# ---------------------------------------------------------------------------
# Cortesía y charla. El nodo conversacional tiene prohibido recomendar sitios,
# así que lo que se mide aquí es que el router no las escale a otro nodo: un
# "gracias" que acabe en el agente geo devuelve una lista de restaurantes que
# nadie ha pedido.

_CONVERSACION: list[dict] = [
    {"id": "conv-01", "pregunta": "Hola, buenos días"},
    {"id": "conv-02", "pregunta": "¿Qué tal? ¿Quién eres?"},
    {"id": "conv-03", "pregunta": "Muchas gracias por la ayuda"},
    {"id": "conv-04", "pregunta": "Vale, perfecto"},
    {"id": "conv-05", "pregunta": "Da igual, déjalo"},
    {"id": "conv-06", "pregunta": "¿En qué puedes ayudarme?"},
    {"id": "conv-07", "pregunta": "Buenas tardes, ¿me echas una mano?"},
    {"id": "conv-08", "pregunta": "Adiós, hasta luego"},
    {"id": "conv-09", "pregunta": "No importa, gracias de todos modos"},
    {"id": "conv-10", "pregunta": "Estupendo, muy amable"},
]


# ---------------------------------------------------------------------------
# Pregunta libre
# ---------------------------------------------------------------------------
# Tomadas de 'JSON/conjunto_evaluacion_final.json'. 'entidades_esperadas' es la
# entidad del chunk del que se generó la pregunta: si la respuesta la nombra,
# la recuperación ha traído lo que tenía que traer.

_PREGUNTA_LIBRE: list[dict] = [
    {
        "id": "libre-01",
        "pregunta": "¿Cuándo se declaró el 2 de julio como un día especial en Jaén y por qué?",
        "entidades_esperadas": ["Lagarto de Jaén"],
    },
    {
        "id": "libre-02",
        "pregunta": (
            "¿Qué tesoros religiosos y elementos arquitectónicos destacados se "
            "pueden encontrar en la Catedral de Jaén?"
        ),
        "entidades_esperadas": ["Catedral de Jaén", "Visitar la Catedral de Jaén"],
    },
    {
        "id": "libre-03",
        "pregunta": "¿Qué historia se puede encontrar en el Arco de San Lorenzo y cuál es su importancia?",
        "entidades_esperadas": ["Arco de San Lorenzo"],
    },
    {
        "id": "libre-04",
        "pregunta": "¿Qué platos típicos de Jaén puedo probar?",
        "entidades_esperadas": ["Lo mejor que hacer"],
    },
    {
        "id": "libre-05",
        "pregunta": "¿Qué es un refugio antiaéreo y cuáles son sus características principales?",
        "entidades_esperadas": [
            "Refugio antiaéreo de Jaén",
            "Visitar un Refugio Antiaéreo, una de las cosas que hacer",
        ],
    },
    {
        "id": "libre-06",
        "pregunta": "¿Cuándo está abierto el Castillo de Santa Catalina y cuánto cuesta la entrada?",
        "entidades_esperadas": [
            "Castillo de Santa Catalina",
            "Pasear por el Castillo de Santa Catalina",
        ],
    },
    {
        "id": "libre-07",
        "pregunta": "¿Cuándo puedo entrar gratis a la Iglesia de San Bartolomé?",
        "entidades_esperadas": ["Iglesia de San Bartolomé"],
    },
    {
        "id": "libre-08",
        "pregunta": (
            "¿Qué actividades se pueden realizar en el Parque Natural de Sierra "
            "de Cazorla y cuáles son los lugares históricos que alberga?"
        ),
        "entidades_esperadas": ["Disfrutar del Parque Natural de Sierra de Cazorla"],
    },
    {
        "id": "libre-09",
        "pregunta": "¿Qué actividades se pueden realizar en los alrededores de Jaén?",
        "entidades_esperadas": ["Lo mejor que hacer"],
    },
    {
        "id": "libre-10",
        "pregunta": "¿El Hotel Condestable Iranzo ofrece aparcamiento privado y cuánto cuesta?",
        "entidades_esperadas": ["Hotel Condestable Iranzo"],
    },
]


# ---------------------------------------------------------------------------
# Recomendación geográfica
# ---------------------------------------------------------------------------
# El campo 'referencia' es la zona desde la que hay que medir. Las cinco que se
# repiten son las que el sistema ofrece cuando no entiende la zona
# (ZONAS_SUGERIDAS), más el Museo Íbero y la Judería, que están lejos del
# centro y separan bien una recomendación por cercanía de una que no lo es.
#
# Ninguna usa la Plaza de la Constitución como referencia a propósito: sus
# coordenadas están mal en los datos y la sitúan a 35 km, así que la distancia
# medida no diría nada del sistema.

_RECOMENDACION_GEO: list[dict] = [
    {
        "id": "geo-01",
        "pregunta": "¿Dónde puedo comer cerca del Parque del Bulevar?",
        "referencia": "Parque del bulevar",
        "tipo_esperado": "restaurante",
    },
    {
        "id": "geo-02",
        "pregunta": "Recomiéndame un restaurante cerca de la Catedral de Jaén",
        "referencia": "Catedral de Jaén",
        "tipo_esperado": "restaurante",
    },
    {
        "id": "geo-03",
        "pregunta": "¿Qué monumentos hay cerca de los Baños Árabes?",
        "referencia": "Baños Árabes",
        "tipo_esperado": "lugar",
    },
    {
        "id": "geo-04",
        "pregunta": "Busco un hotel por la zona del centro histórico",
        "referencia": "Catedral de Jaén",
        "tipo_esperado": "hotel",
    },
    {
        "id": "geo-05",
        "pregunta": "¿Dónde puedo cenar cerca del Castillo de Santa Catalina?",
        "referencia": "Castillo de Santa Catalina",
        "tipo_esperado": "restaurante",
    },
    {
        "id": "geo-06",
        "pregunta": "¿Qué puedo visitar en los alrededores del Museo Íbero?",
        "referencia": "Museo Íbero",
        "tipo_esperado": "lugar",
    },
    # Las dos siguientes preguntaban por el barrio de la Magdalena y por la
    # Judería. Las dos entidades están indexadas, pero ninguna tiene
    # coordenadas: el sistema sabe resolver la zona y aun así no había desde
    # dónde medir, así que la pregunta no servía para lo que se quería medir.
    # Se cambian por dos sitios del mismo barrio que sí las tienen.
    {
        "id": "geo-07",
        "pregunta": "Recomiéndame sitios para ver cerca de la Iglesia de la Magdalena",
        "referencia": "Iglesia de la Magdalena",
        "tipo_esperado": "lugar",
    },
    {
        "id": "geo-08",
        "pregunta": "¿Hay algún alojamiento cerca del Arco de San Lorenzo?",
        "referencia": "Arco de San Lorenzo",
        "tipo_esperado": "hotel",
    },
    {
        "id": "geo-09",
        "pregunta": "Dime bares de tapas cerca del Parque del Bulevar",
        "referencia": "Parque del bulevar",
        "tipo_esperado": "restaurante",
    },
    {
        "id": "geo-10",
        "pregunta": "¿Qué hay para visitar junto a la Basílica de San Ildefonso?",
        "referencia": "Basílica de San Ildefonso",
        "tipo_esperado": "lugar",
    },
]


# ---------------------------------------------------------------------------
# Planificación de itinerario
# ---------------------------------------------------------------------------
# 'dias_esperados' es el número de días que pide la frase. Las que no lo dicen
# (itin-05, itin-09) llevan el valor que el planificador toma por defecto, que
# es un día; sirven para ver si el sistema se inventa un viaje más largo.

_PLANIFICAR_ITINERARIO: list[dict] = [
    {
        "id": "itin-01",
        "pregunta": "Planifícame un día en Jaén",
        "dias_esperados": 1,
    },
    {
        "id": "itin-02",
        "pregunta": "Quiero un itinerario de fin de semana en Jaén, sábado y domingo",
        "dias_esperados": 2,
    },
    {
        "id": "itin-03",
        "pregunta": "Hazme una ruta de tres días por Jaén con alojamiento",
        "dias_esperados": 3,
    },
    {
        "id": "itin-04",
        "pregunta": "Voy a estar dos días en Jaén, ¿qué plan me propones?",
        "dias_esperados": 2,
    },
    {
        "id": "itin-05",
        "pregunta": "Organízame la visita a Jaén, quiero ver lo imprescindible",
        "dias_esperados": 1,
    },
    {
        "id": "itin-06",
        "pregunta": "Llego el viernes por la tarde y me voy el domingo, planifícamelo",
        "dias_esperados": 3,
    },
    {
        "id": "itin-07",
        "pregunta": "Necesito un plan para el sábado en Jaén, con comida y cena",
        "dias_esperados": 1,
    },
    {
        "id": "itin-08",
        "pregunta": "Prepárame un itinerario de cuatro días en Jaén",
        "dias_esperados": 4,
    },
    {
        "id": "itin-09",
        "pregunta": "Quiero una ruta por los monumentos de Jaén con horarios",
        "dias_esperados": 1,
    },
    {
        "id": "itin-10",
        "pregunta": "Haz un plan de dos días en Jaén que incluya los Baños Árabes",
        "dias_esperados": 2,
    },
]


# ---------------------------------------------------------------------------
# Conjunto completo
# ---------------------------------------------------------------------------

def _con_intencion(preguntas: list[dict], intencion: str) -> list[dict]:
    """Etiqueta un bloque de preguntas con su intención esperada."""
    return [{**p, "intencion": intencion} for p in preguntas]


PREGUNTAS: list[dict] = (
    _con_intencion(_CONVERSACION,           "conversacion")
    + _con_intencion(_PREGUNTA_LIBRE,        "pregunta_libre")
    + _con_intencion(_RECOMENDACION_GEO,     "recomendacion_geo")
    + _con_intencion(_PLANIFICAR_ITINERARIO, "planificar_itinerario")
)


def preguntas_de(intencion: str) -> list[dict]:
    """
    Devuelve las preguntas etiquetadas con una intención.

    Parámetros
    ----------
    intencion : str
        Una de las cuatro de `INTENCIONES`.

    Retorna
    -------
    list[dict]
        Las preguntas de esa intención, en el orden en que están escritas.
    """
    return [p for p in PREGUNTAS if p["intencion"] == intencion]


if __name__ == "__main__":
    print(f"Preguntas del conjunto: {len(PREGUNTAS)}")
    for intencion in INTENCIONES:
        bloque = preguntas_de(intencion)
        print(f"  {intencion:24s} {len(bloque):2d}")
        for pregunta in bloque:
            print(f"      [{pregunta['id']}] {pregunta['pregunta']}")
