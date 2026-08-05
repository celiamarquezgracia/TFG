"""
agents/geo_agent.py
====================
Nodo 3 del grafo LangGraph: Agente de Geo-Recomendaciones (Ruta B).

Este nodo se activa cuando el router detecta la intención
'recomendacion_geo': el turista quiere encontrar sitios (monumentos,
restaurantes u hoteles) cerca de su ubicación actual.

A diferencia del agente de conocimiento (RAG cultural), este nodo
pone el énfasis en la PROXIMIDAD FÍSICA: los resultados se ordenan
por distancia real desde las coordenadas del turista y el LLM actúa
como un conserje GPS que justifica cada recomendación con la distancia.

Flujo interno:
--------------
  1. PUNTO DE REFERENCIA     : localiza la zona o el monumento que el
                               turista nombra ("cerca del Parque del
                               Bulevar") y lo convierte en coordenadas
                               reales. Si no nombra ninguno, se mantiene
                               el del estado; si nombra uno que no se
                               puede situar, se le pide que concrete y
                               no se llega a invocar al LLM.

  2. CLASIFICACIÓN DEL TIPO  : detecta si el usuario busca un lugar, un
                               restaurante o un hotel, sobre el mensaje
                               YA SIN la mención de la referencia. Si el
                               mensaje no lo dice ("dime otros"), hereda
                               el tipo del turno anterior.

  3. RECUPERACIÓN GEO        : llama a 'buscar_por_cercania' desde ese
                               punto y con el tipo de entidad detectado,
                               descartando lo ya recomendado cuando el
                               turista pide más opciones.

  4. GENERACIÓN GPS          : el LLM usa las distancias reales (en km)
                               para redactar recomendaciones cercanas y
                               con referencias espaciales concretas. Solo
                               ve los mensajes del turista, nunca sus
                               propias respuestas anteriores.

Dependencias:
-------------
  - langchain-openai  >= 1.1.0
  - langchain-core    >= 1.2.0
  - python-dotenv     >= 0.21.0
  - services.motor_busqueda_geo    (módulo propio del proyecto)
  - services.resolutor_ubicacion   (módulo propio del proyecto)
"""

import logging
import os
import re
import unicodedata

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from agents.state import AgentState
from services.motor_busqueda_geo import buscar_por_cercania, normalizar_nombre_entidad
from services.resolutor_ubicacion import (
    PUNTO_POR_DEFECTO,
    ZONAS_SUGERIDAS,
    resolver_punto_referencia,
)

load_dotenv()

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuración
# ---------------------------------------------------------------------------

_MODEL_CHAT: str = "15 - Apertus-8B-Instruct-2509 - A new swiss model from September 2025"

# Número de sitios cercanos a recuperar y presentar al turista.
_TOP_N_RESULTADOS: int = 5

# Chunks que se le piden a ChromaDB ANTES de deduplicar y ordenar por
# distancia. El valor por defecto del motor (15) solo funcionaba de casualidad
# mientras el punto de referencia era siempre el centro: como la búsqueda
# semántica tiende a devolver lo más céntrico, los 15 candidatos ya estaban
# cerca. En cuanto la referencia se mueve, el pool decide qué sitios pueden
# siquiera competir por ser el más cercano. Medido con "dónde comer cerca del
# Parque del Bulevar":
#
#   pool  15 → BULÉ (184 m), Almirez (480 m) y luego saltos a 1,8-2 km
#   pool  60 → entra Yakibérico (120 m), el más cercano de verdad
#   pool 150 → los seis primeros coinciden con el cálculo sobre el JSON completo
#
# 150 es el mismo tamaño que ya usa el planificador de itinerarios, y cubre de
# sobra las 192 fichas de restaurante y las 53 de hotel de la colección.
_TOP_K_CANDIDATOS: int = 150

# Cuántos mensajes del turista ve el LLM. Ver la nota del paso 9 sobre por qué
# no ve ninguna respuesta propia. Este número se midió aparte, con la
# conversación completa de una sesión real:
#
#   4 mensajes → ante "Conde duque" seguía enganchado a la Plaza de la
#                Constitución, nombrada dos turnos antes, y le reasignaba a
#                ella las distancias medidas desde la Cervecería Conde Duque.
#   1 mensaje  → esa contaminación desaparece.
#
# Con 1 se rompía en cambio "dime otros", que a solas no dice nada y dejaba al
# modelo sin saber de qué pedía más; eso se resuelve reescribiendo el mensaje
# (ver '_PETICION_MAS_REESCRITA'), no ampliando el historial.
_HISTORIAL_TURISTA: int = 1

# Longitud máxima del detalle de cada sitio en el contexto del LLM. Sin tope,
# fichas como la del Parador encadenan más de treinta servicios y engordan el
# prompt sin mejorar la recomendación.
_MAX_DETALLE: int = 320

# Etiquetas de campo con las que se indexaron los chunks, y la forma en prosa
# con la que se sustituyen. Prohibirlas en el prompt NO funciona: el modelo las
# copia igualmente (se probó, y seguía escribiendo "Puntuación: 3,0.
# Categoria: 3 estrellas."). Se eliminan del contexto para que, aunque el
# modelo copie, lo que copie ya se lea como una frase.
_ETIQUETAS_A_PROSA: tuple[tuple[str, str], ...] = (
    (r"Puntuaci[oó]n\s*:\s*",           "valoración de "),
    (r"Categor[ií]a\s*:\s*",            "categoría de "),
    # "habitaciones con Habitaciones insonorizadas..." quedaba redundante,
    # porque los valores del campo ya empiezan por "Habitaciones".
    (r"Detalles de habitaci[oó]n\s*:\s*", "cuenta con "),
    (r"Tipos disponibles\s*:\s*",       "dispone de "),
    (r"Tipos de cocina\s*,?\s*",        "cocina "),
    (r"Tipos de comidas\s*,?\s*",       "sirve "),
    (r"Servicios\s*:\s*",               "ofrece "),
    (r"Caracter[ií]sticas\s*:\s*",      ""),
    (r"Descripci[oó]n\s*:\s*",          ""),
    (r"VENTAJAS\s*,?\s*",               ""),
    (r"Idiomas\s*:\s*",                 "idiomas: "),
)

# ---------------------------------------------------------------------------
# Mapa de palabras clave → tipo de entidad en ChromaDB
# ---------------------------------------------------------------------------
# Cada entrada relaciona un conjunto de palabras que el turista podría usar
# con el valor 'tipo' exacto almacenado como metadato en la colección.

_PALABRAS_RESTAURANTE: frozenset[str] = frozenset({
    "comer", "restaurante", "tapas", "cenar", "cena", "almorzar",
    "almuerzo", "bar", "cafetería", "cafeteria", "comida", "gastronomía",
    "gastronomia", "comer algo", "donde comer", "donde cenar",
})

_PALABRAS_HOTEL: frozenset[str] = frozenset({
    "dormir", "hotel", "hostal", "alojamiento", "hospedaje", "pensión",
    "pension", "habitación", "habitacion", "cama", "pernoctar",
    "apartamento", "albergue", "quedarme", "quedarnos",
    "donde dormir", "donde quedarme", "donde alojarme",
})

# 'lugar' es el tipo por defecto, pero también hace falta saber cuándo el
# turista lo ha pedido de verdad. Sin esta lista no se puede distinguir
# "¿qué monumentos puedo visitar?" de un "dime otros" que no dice nada, y al
# heredar el tipo de la conversación el primero acabaría buscando
# restaurantes. Se comprueba la ÚLTIMA, para que "un restaurante cerca de la
# catedral" siga siendo una búsqueda de restaurantes.
_PALABRAS_LUGAR: frozenset[str] = frozenset({
    "monumento", "museo", "iglesia", "catedral", "castillo", "palacio",
    "parque", "jardín", "jardin", "plaza", "mirador", "basílica", "basilica",
    "convento", "ermita", "muralla", "yacimiento", "patrimonio", "atractivo",
    "visitar", "ver", "conocer", "hacer", "turismo", "turístico", "turistico",
    "ruta", "paseo", "cultura", "cultural", "histórico", "historico",
    "que visitar", "que ver", "que hacer", "sitios de interés",
    "lugares de interés", "lugar de interés",
})


# Los conjuntos de arriba se preparan una sola vez separando las claves de una
# palabra (que se comparan contra los tokens del mensaje) de las de varias (que
# se buscan como subcadena). Todo sin acentos, para que "pensión" y "pension"
# o "dónde comer" y "donde comer" se traten igual.

def _sin_acentos(texto: str) -> str:
    """Devuelve el texto en minúsculas y sin tildes ni diacríticos."""
    return "".join(
        c for c in unicodedata.normalize("NFD", texto.lower())
        if unicodedata.category(c) != "Mn"
    )


def _separar_claves(palabras: frozenset[str]) -> tuple[frozenset[str], tuple[str, ...]]:
    """Divide un conjunto de claves en las de una palabra y las de varias."""
    normalizadas = {_sin_acentos(p) for p in palabras}
    return (
        frozenset(p for p in normalizadas if " " not in p),
        tuple(p for p in normalizadas if " " in p),
    )


_UNA_RESTAURANTE, _VARIAS_RESTAURANTE = _separar_claves(_PALABRAS_RESTAURANTE)
_UNA_HOTEL,       _VARIAS_HOTEL       = _separar_claves(_PALABRAS_HOTEL)
_UNA_LUGAR,       _VARIAS_LUGAR       = _separar_claves(_PALABRAS_LUGAR)

# Etiqueta legible de cada tipo, para cuando el tipo se hereda de la
# conversación y no viene de analizar el mensaje.
_ETIQUETAS_TIPO: dict[str, str] = {
    "lugar":       "lugares de interés",
    "restaurante": "restaurantes",
    "hotel":       "hoteles",
}

# Formas de pedir más de lo mismo. Estos mensajes no dicen qué se busca ni
# dónde: heredan el tipo y la zona del turno anterior, y sobre todo NO deben
# devolver otra vez lo ya recomendado.
_PATRON_MAS = re.compile(
    r"\b("
    r"otros?|otras?|mas|alguno?s?\s+mas|alguna?s?\s+mas|"
    r"diferentes?|distintos?|adicionales|alternativas?|"
    r"dime\s+mas|ensename\s+mas|algo\s+diferente|algo\s+mas"
    r")\b"
)

# ---------------------------------------------------------------------------
# NOTA sobre el filtro de precio
# ---------------------------------------------------------------------------
# El campo 'rango_precio' está embebido en el TEXTO del chunk
# (ej: "Rango de precio: económico"), NO como metadato de ChromaDB.
# ChromaDB solo puede filtrar por metadatos indexados. Por tanto,
# el filtro where={"rango_precio": "bajo"} siempre devuelve 0 resultados.
#
# La estrategia correcta es dejar que la búsqueda semántica encuentre
# los restaurantes relevantes (el embedding del texto incluye el precio)
# y mencionar la preferencia de precio en el prompt del sistema para que
# el LLM la tenga en cuenta al redactar la respuesta.
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Prompt del sistema para el agente GPS
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT_GEO = """Eres un conserje de hotel local y guía experto en la ciudad de Jaén, España.

Tu misión es presentar las siguientes recomendaciones de {tipo_etiqueta} al turista de forma cercana, natural y profesional.

PUNTO DE REFERENCIA: {punto_referencia}

REGLAS OBLIGATORIAS:
1. TRANSPARENCIA ESPACIAL (CRÍTICO): Todas las distancias del CONTEXTO están medidas desde el PUNTO DE REFERENCIA indicado arriba. Nómbralo en tu primera frase tal como aparece ahí. NO lo sustituyas por otro sitio ni añadas suposiciones sobre dónde se encuentra el turista. Si en el historial aparece cualquier otro lugar, plaza o monumento, NO es el punto de referencia y las distancias NO están medidas desde él: no lo menciones como si lo fuera.
2. Indica la distancia de cada sitio entre paréntesis al inicio del elemento de forma sutil. Evita frases repetitivas.
3. Usa EXCLUSIVAMENTE la información del CONTEXTO proporcionado. No inventes datos.
4. Responde en el mismo idioma que el usuario y mantén el orden del contexto.
5. PREFERENCIA DE PRECIO: Si el usuario mencionó una preferencia de precio (barato, económico, caro, etc.), tenla en cuenta para ordenar o destacar las opciones del contexto que más encajen. No inventes precios que no aparezcan en el contexto.
6. REDACCIÓN (CRÍTICO): El CONTEXTO es material en bruto, no un texto para copiar. Escribe con tus palabras, en frases completas. Está PROHIBIDO reproducir las etiquetas de campo del contexto ("Características:", "Puntuación:", "Categoria:", "Detalles de habitación:", "Tipos disponibles:", "Servicios:") y también los guiones y la enumeración con la que se te presenta. Convierte esos datos en prosa: en vez de "Características: Tipos de cocina, Italiana, Pizza", escribe "cocina italiana y pizzería".

CONTEXTO DE SITIOS CERCANOS:
{contexto}"""

# Las dos formas del punto de referencia. Antes esto era una regla del prompt
# ("si el usuario NO ha especificado un monumento, aclara que tomas el centro")
# y el modelo tenía que deducir cuál de los dos casos era. No podía: el agente
# nunca miraba si el turista había nombrado una zona, así que ante "¿dónde
# comer cerca del Parque del Bulevar?" respondía que no sabía dónde estaba el
# turista y le daba los restaurantes de la Catedral. Ahora el caso lo decide el
# código y al modelo se le entrega ya resuelto: es la misma lección de siempre
# con Apertus-8B, cambiar lo que ve en vez de pedirle que razone.
_REFERENCIA_INDICADA = (
    "{nombre}. Lo ha nombrado el propio turista en la conversación, así que da "
    "por hecho que busca por esa zona y NO le digas que desconoces su ubicación."
)

_REFERENCIA_POR_DEFECTO = (
    "{nombre}. El turista NO ha dicho desde dónde busca, así que acláraselo en "
    "la primera frase: has tomado ese punto como partida."
)

# Respuesta cuando el turista sí nombra una zona pero no se puede situar en el
# mapa. No se invoca al LLM: con un contexto calculado desde el sitio
# equivocado, cualquier respuesta suya sería una recomendación con distancias
# falsas, que es justo el fallo que este cambio viene a corregir.
_MENSAJE_ZONA_DESCONOCIDA = (
    "Me pides {tipo_etiqueta} por «{mencion}», pero no consigo situar ese punto "
    "en mi mapa de Jaén, y prefiero decírtelo antes que darte distancias que no "
    "son. ¿Te sirve alguna de estas zonas como referencia: {zonas}? También vale "
    "cualquier monumento concreto (la Catedral, los Baños Árabes, el Castillo…)."
)

# Caso distinto y menos frecuente: el sitio SÍ está en la base, pero con unas
# coordenadas que no son suyas. Merece un mensaje propio porque la salida para
# el turista también es otra: no gana nada reformulando, y lo que hay detrás es
# un dato que hay que corregir en la base, no una limitación del asistente.
# El turista ha pedido más opciones y ya no quedan. Decirlo es la alternativa
# honesta a lo que hacía antes: con los mismos cinco sitios delante y la orden
# de dar otros, el modelo se inventaba "La Taberna del Bulevar (a 200 metros)",
# "El Bulevar (a 250 metros)", "El Rincón del Bulevar (a 350 metros)"… nombres
# que no existen, con distancias redondas que delatan que no salían de ningún
# cálculo.
_MENSAJE_SIN_MAS_OPCIONES = (
    "Ya te he enseñado {cuantos} {tipo_etiqueta} y no me quedan más por esa "
    "zona en mi base de conocimiento; prefiero decírtelo a inventarme sitios "
    "que no existen. Si quieres, probamos desde otro punto de referencia "
    "distinto de {nombre}, o te busco otro tipo de sitio."
)

# "Dime otros" no dice ni qué se busca ni dónde: a solas delante del modelo, lo
# deja sin nada a lo que agarrarse y vuelve a inventar. En vez de compensarlo
# ampliando el historial —que arrastra los sitios de turnos anteriores y los
# mezcla—, se le entrega la petición ya explícita, montada con lo que el código
# acaba de resolver. El turista escribe "dime otros"; el modelo lee la petición
# completa.
#
# El mismo problema tienen los mensajes que son SOLO el nombre de una zona
# ("centro histórico", "Conde duque"), típicos cuando el turista contesta a la
# pregunta de qué zona quiere. Tampoco piden nada, y el modelo se ponía a
# describir el barrio —con distancias inventadas— en vez de listar los hoteles
# que tenía en el contexto.
#
# La petición se redacta en POSITIVO, y esto no es un detalle de estilo. La
# primera versión decía "distintos de los que ya me has recomendado antes", y
# el resultado fue peor que no tocar nada: como al modelo ya no se le pasan sus
# respuestas anteriores, no tiene ni idea de qué recomendó, así que daba por
# hecho que lo anterior era lo que tenía delante —el CONTEXTO— y se inventaba
# nombres para no repetirlo ("Restaurante La Casona", a 700 metros redondos).
# De descartar lo ya visto se encarga el código antes de armar el contexto; al
# modelo solo hay que pedirle que presente lo que se le da.
_PETICION_REESCRITA = (
    "Recomiéndame {tipo_etiqueta} cerca de {nombre}."
)

# Mínimo de palabras con contenido que debe quedar en el mensaje, una vez
# descontado el nombre de la zona, para considerar que el turista ha pedido
# algo y no se ha limitado a nombrar un sitio.
_MIN_PALABRAS_PETICION: int = 2

_MENSAJE_COORDENADAS_MALAS = (
    "Tengo «{mencion}» en mi base de conocimiento, pero con unas coordenadas "
    "que no corresponden a Jaén, así que cualquier distancia que te diera desde "
    "ahí sería falsa. Prefiero no inventármela. Si me das otra referencia "
    "cercana ({zonas}) o un monumento concreto, te busco {tipo_etiqueta} al "
    "momento."
)


# ---------------------------------------------------------------------------
# Funciones auxiliares
# ---------------------------------------------------------------------------

def _detectar_tipo_entidad(texto: str) -> tuple[str, str, bool]:
    """
    Analiza el mensaje del usuario e infiere el tipo de entidad buscada.

    Acertar aquí es CRÍTICO: si el tipo se detecta mal, la búsqueda se hace
    sobre la colección equivocada y el LLM recibe un contexto que no responde
    a la pregunta. Ante "¿Qué hoteles hay en Jaén?" se recuperaban monumentos
    y el modelo, sin un solo hotel delante, se los inventaba.

    Por eso la comparación contempla tres cosas que antes no:
      - El PLURAL. Las claves están en singular y la comparación era por token
        exacto, así que "hotel" acertaba pero "hoteles" no; lo mismo con
        "restaurantes", "bares" o "alojamientos". Se prueban también las
        formas sin la terminación de plural.
      - Las claves de VARIAS PALABRAS ("donde comer", "donde dormir"), que al
        comparar token a token no podían casar nunca y eran entradas muertas.
      - Los ACENTOS, para que "pensión" y "pension" se traten igual.

    Parámetros
    ----------
    texto : str
        Texto del último mensaje del usuario.

    Retorna
    -------
    tuple[str, str, bool]
        - tipo_entidad : valor exacto del metadato en ChromaDB
                         ("lugar", "restaurante" o "hotel").
        - tipo_etiqueta: etiqueta legible para el prompt del LLM
                         ("lugares de interés", "restaurantes" u "hoteles").
        - explicito    : True si el tipo se ha deducido de una palabra del
                         mensaje; False si es el valor por defecto. Lo
                         necesita el nodo para saber cuándo heredar el tipo
                         de la conversación (ver 'agente_geo'): un "dime
                         otros" no dice qué busca, y darlo por 'lugar' es
                         lo que hacía que el modelo se inventara los
                         restaurantes.
    """
    texto_normalizado = _sin_acentos(texto)
    tokens = set(re.findall(r"\b\w+\b", texto_normalizado))

    # Cada token aporta también su forma sin plural, así que basta con
    # mantener las claves en singular.
    formas: set[str] = set()
    for token in tokens:
        formas.add(token)
        if len(token) > 4 and token.endswith("es"):
            formas.add(token[:-2])      # hoteles -> hotel, bares -> bar
        if len(token) > 3 and token.endswith("s"):
            formas.add(token[:-1])      # restaurantes -> restaurante

    for una_palabra, varias_palabras, tipo, etiqueta in (
        (_UNA_RESTAURANTE, _VARIAS_RESTAURANTE, "restaurante", "restaurantes"),
        (_UNA_HOTEL,       _VARIAS_HOTEL,       "hotel",       "hoteles"),
        (_UNA_LUGAR,       _VARIAS_LUGAR,       "lugar",       "lugares de interés"),
    ):
        if formas & una_palabra:
            return tipo, etiqueta, True
        if any(clave in texto_normalizado for clave in varias_palabras):
            return tipo, etiqueta, True

    # Las palabras de 'lugar' no se enumeran: es el tipo por defecto. Por eso
    # aquí no se sabe si el turista ha pedido monumentos o si sencillamente no
    # ha dicho qué busca, y se marca como no explícito.
    return "lugar", "lugares de interés", False


def _es_peticion_de_mas(texto: str) -> bool:
    """
    Indica si el turista está pidiendo más opciones de lo ya recomendado.

    "Dime otros" es el mensaje que destapó el peor fallo del nodo: no nombra
    ni el tipo ni la zona, así que el tipo caía al valor por defecto ('lugar'),
    la búsqueda devolvía monumentos y el modelo —al que se le acababa de pedir
    restaurantes— se inventaba cinco nombres con distancias redondas.

    Parámetros
    ----------
    texto : str  Texto del último mensaje del usuario.

    Retorna
    -------
    bool  True si el mensaje pide más opciones.
    """
    return bool(_PATRON_MAS.search(_sin_acentos(texto)))


def _es_mensaje_sin_peticion(texto_sin_referencia: str) -> bool:
    """
    Indica si al mensaje, quitada la zona, no le queda ninguna petición.

    Es lo que pasa cuando el turista contesta a "¿qué zona te sirve de
    referencia?" con el nombre a secas: "centro histórico", "Conde duque".
    El mensaje se entiende perfectamente en la conversación, pero por sí solo
    no pide nada, y el modelo respondía describiendo el barrio —con distancias
    inventadas— en vez de listar los hoteles que tenía en el contexto.

    Parámetros
    ----------
    texto_sin_referencia : str
        Mensaje del turista una vez descontada la mención de la zona.

    Retorna
    -------
    bool  True si no queda petición y hay que reescribirla.
    """
    palabras_utiles = [
        palabra for palabra in re.findall(r"\w+", texto_sin_referencia)
        if len(palabra) >= 3
    ]
    return len(palabras_utiles) < _MIN_PALABRAS_PETICION


def _extraer_ultimo_mensaje_usuario(messages: list) -> str:
    """
    Devuelve el texto del último HumanMessage del historial.

    Parámetros
    ----------
    messages : list[BaseMessage]
        Historial de mensajes del estado del grafo.

    Retorna
    -------
    str  Contenido del último mensaje del usuario, o "" si no hay ninguno.
    """
    for mensaje in reversed(messages):
        if isinstance(mensaje, HumanMessage):
            return mensaje.content
    return ""


def _limpiar_texto_chunk(texto: str, nombre: str) -> str:
    """
    Convierte el texto crudo de un chunk en prosa presentable.

    Los chunks se indexaron con una forma pensada para el buscador, no para
    leerse: empiezan por "Hotel: <nombre>." y traen listas de Python literales
    ("Detalles de habitación: ['Aire acondicionado', 'Caja fuerte']"), a veces
    vacías. Apertus-8B no las reformula: las copia tal cual a la respuesta, y
    el turista acaba leyendo corchetes y comillas.

    En vez de pedirle al modelo que no copie —cosa que no cumple—, se le
    entrega el contexto ya legible, de modo que copiarlo deje de ser un
    problema.

    Parámetros
    ----------
    texto  : str  Texto del chunk tal como está en ChromaDB.
    nombre : str  Nombre de la entidad, que suele venir repetido al principio.

    Retorna
    -------
    str  Texto en prosa, sin corchetes, comillas ni campos vacíos.
    """
    limpio = " ".join((texto or "").split())

    # Cabecera "Hotel: Hotel Xauen." — el nombre ya se indica aparte.
    limpio = re.sub(
        r"^(Lugar|Restaurante|Hotel)\s*:\s*[^.]{0,80}\.\s*", "", limpio, flags=re.I
    )
    limpio = re.sub(r"^Descripci[oó]n\s*:\s*", "", limpio, flags=re.I)

    # Campos sin contenido: "Tipos disponibles: []", "Servicios: No especificado".
    limpio = re.sub(r"[^.:]{1,40}:\s*\[\s*\]\s*\.?", "", limpio)
    limpio = re.sub(r"[^.:]{1,40}:\s*(N/A|No especificado)\s*\.?", "", limpio, flags=re.I)

    # Listas de Python -> enumeración normal.
    def _lista_a_prosa(coincidencia: re.Match) -> str:
        elementos = [
            e.strip(" '\"")
            for e in coincidencia.group(1).split("',")
        ]
        elementos = [e for e in elementos if e]
        return ", ".join(elementos)

    limpio = re.sub(r"\[([^\[\]]*)\]", _lista_a_prosa, limpio)

    # Etiquetas de campo -> prosa.
    for patron, sustituto in _ETIQUETAS_A_PROSA:
        limpio = re.sub(patron, sustituto, limpio)

    # El nombre solo se quita si ENCABEZA el texto. Quitarlo en mitad de una
    # frase dejaba oraciones rotas ("Bienvenido a, una fantástica opción").
    if nombre:
        limpio = re.sub(rf"^{re.escape(nombre)}\s*[.:,]?\s*", "", limpio)

    limpio = re.sub(r"\s+([.,;])", r"\1", limpio)
    limpio = re.sub(r"\.\s*\.", ".", limpio)
    limpio = " ".join(limpio.split()).strip(" .,;")

    if not limpio:
        return "Sin detalles adicionales."

    # Recorte: algunos chunks encadenan decenas de servicios y disparan el
    # tamaño del prompt sin aportar nada a una recomendación de cinco sitios.
    if len(limpio) > _MAX_DETALLE:
        corte = limpio[:_MAX_DETALLE]
        ultimo_punto = corte.rfind(". ")
        limpio = (
            corte[:ultimo_punto + 1] if ultimo_punto > _MAX_DETALLE // 2
            else corte.rsplit(" ", 1)[0] + "…"
        )

    return limpio


def _formatear_contexto_geo(chunks: list[dict]) -> str:
    """
    Convierte la lista de chunks en un bloque de texto para el prompt del LLM.

    Cada sitio se presenta como una línea de lista corriente con su distancia
    real, para que el modelo pueda citarla como referencia espacial.

    Se evitan a propósito los marcadores del tipo "[Opción 1 — ... | ...]" que
    se usaban antes: el modelo los reproducía literalmente en la respuesta al
    turista, corchetes incluidos.

    Parámetros
    ----------
    chunks : list[dict]
        Resultados de 'buscar_por_cercania', con claves:
        'nombre', 'distancia_km' y 'texto'.

    Retorna
    -------
    str  Texto del contexto enriquecido con distancias.
    """
    if not chunks:
        return "No se han encontrado sitios de ese tipo en la zona."

    bloques: list[str] = []
    for chunk in chunks:
        distancia_km = chunk.get("distancia_km", 0.0)

        # Representar la distancia de forma legible
        if distancia_km < 1.0:
            distancia_str = f"a {int(round(distancia_km * 1000))} metros"
        else:
            distancia_str = f"a {round(distancia_km, 1)} km"

        nombre = chunk["nombre"]
        detalle = _limpiar_texto_chunk(chunk.get("texto", ""), nombre)

        bloques.append(f"- {nombre} ({distancia_str}): {detalle}")

    return "\n".join(bloques)


# ---------------------------------------------------------------------------
# Nodo principal del grafo
# ---------------------------------------------------------------------------

def agente_geo(state: AgentState) -> dict:
    """
    Nodo LangGraph: Agente de Geo-Recomendaciones.

    Detecta qué tipo de sitio busca el turista, recupera los más cercanos
    desde ChromaDB usando como origen la zona que el propio turista nombra
    —o la última que se resolvió—, y genera recomendaciones contextualizadas
    con referencias espaciales concretas.

    Parámetros
    ----------
    state : AgentState
        Estado compartido del grafo. Se leen:
          - 'messages'         : historial de conversación.
          - 'ubicacion_actual' : punto de referencia vigente.

    Retorna
    -------
    dict
        Campos del estado modificados:
          - 'contexto_recuperado' : list[str]  Textos de los chunks usados.
          - 'ubicacion_actual'    : dict       Punto de referencia empleado,
                                    con 'nombre' y 'origen' además de las
                                    coordenadas, para que el siguiente turno
                                    siga en la misma zona.
          - 'messages'            : list       Nuevo AIMessage de respuesta.
    """
    logger.info("[GeoAgent] Iniciando búsqueda geo-semántica...")

    # -- 1. Extraer el mensaje del usuario ----------------------------------
    mensaje_usuario = _extraer_ultimo_mensaje_usuario(state["messages"])

    if not mensaje_usuario:
        logger.warning("[GeoAgent] Historial sin mensajes del usuario.")
        mensaje_usuario = "sitios que visitar en Jaén"

    # -- 2. Resolver el punto de referencia de la búsqueda -------------------
    # Va ANTES de detectar el tipo a propósito. La mención de la referencia se
    # descuenta del mensaje antes de decidir qué busca el turista, porque si no
    # el propio sitio de referencia cambia la búsqueda: "y por la plaza de la
    # Constitución?" contiene "plaza", y con eso el nodo pasaba a buscar
    # monumentos justo cuando la conversación iba de restaurantes.
    referencia = resolver_punto_referencia(mensaje_usuario)

    texto_sin_referencia = mensaje_usuario
    if referencia is not None:
        texto_sin_referencia = re.sub(
            re.escape(referencia["mencion"]), " ",
            _sin_acentos(mensaje_usuario),
        )

    # -- 3. Detectar el tipo de entidad que busca el turista ----------------
    # Si el mensaje no dice qué busca, se hereda el tipo del turno anterior.
    # Sin esto, "dime otros" o "Conde duque" caían al tipo por defecto
    # ('lugar'), la búsqueda devolvía monumentos y el modelo, al que se le
    # seguían pidiendo restaurantes, se los inventaba con nombres plausibles
    # ("La Taberna del Bulevar", a 200 metros redondos) porque no tenía ni uno
    # solo en el contexto.
    tipo_entidad, tipo_etiqueta, tipo_explicito = _detectar_tipo_entidad(
        texto_sin_referencia
    )
    tipo_previo = state.get("ultimo_tipo_geo") or ""

    if not tipo_explicito and tipo_previo:
        tipo_entidad  = tipo_previo
        tipo_etiqueta = _ETIQUETAS_TIPO[tipo_previo]
        logger.info(
            "[GeoAgent] Tipo heredado de la conversación: '%s'", tipo_entidad
        )
    else:
        logger.info(
            "[GeoAgent] Tipo detectado: '%s' (%s)", tipo_entidad, tipo_etiqueta
        )

    # Petición de más opciones: se reutiliza la consulta que sí describía lo
    # que buscaba, porque el embedding de "dime otros" no representa nada.
    pide_mas = _es_peticion_de_mas(mensaje_usuario)
    consulta = mensaje_usuario

    if pide_mas and state.get("ultima_consulta_geo"):
        consulta = state["ultima_consulta_geo"]
        logger.info("[GeoAgent] Petición de más opciones. Consulta: %r", consulta)

    # Lo ya recomendado solo se descarta cuando el turista pide MÁS. Una
    # pregunta nueva empieza de cero y puede repetir sitios con normalidad.
    ya_mostrados: set[str] = set(state.get("sitios_recomendados") or []) if pide_mas else set()

    # -- 4. Aplicar el punto de referencia -----------------------------------
    # Prioridad: la zona que el turista nombra en ESTE mensaje manda sobre la
    # ubicación que arrastra el estado. Si no nombra ninguna, se conserva la
    # última que se resolvió, para que "¿y para cenar?" siga en la misma zona.
    if referencia is not None and not referencia["resuelto"]:
        logger.warning(
            "[GeoAgent] Zona nombrada pero no situada: %r (%s)",
            referencia["mencion"],
            "coordenadas inválidas" if referencia.get("coords_invalidas")
            else "desconocida",
        )
        plantilla = (
            _MENSAJE_COORDENADAS_MALAS if referencia.get("coords_invalidas")
            else _MENSAJE_ZONA_DESCONOCIDA
        )
        # El tipo se guarda IGUALMENTE, aunque el turno no llegue a buscar
        # nada. Si no, se pierde: "dime hoteles por el centro de Jaén" acababa
        # aquí, el 'hotel' no se anotaba, y al concretar la zona en el turno
        # siguiente ("centro histórico", que ya no nombra el tipo) se heredaba
        # el de la última búsqueda que sí se completó —restaurantes— y el
        # turista recibía restaurantes después de pedir hoteles dos veces.
        return {
            "contexto_recuperado": [],
            "ultimo_tipo_geo":     tipo_entidad,
            "ultima_consulta_geo": state.get("ultima_consulta_geo", ""),
            "messages": [AIMessage(content=plantilla.format(
                tipo_etiqueta = tipo_etiqueta,
                mencion       = referencia["mencion"],
                zonas         = ", ".join(ZONAS_SUGERIDAS),
            ))],
        }

    ubicacion       = dict(state.get("ubicacion_actual") or PUNTO_POR_DEFECTO)
    clave_referencia = ""

    if referencia is not None:
        ubicacion = {
            "lat":    referencia["lat"],
            "lon":    referencia["lon"],
            "nombre": referencia["nombre"],
            "origen": "mensaje",
        }
        clave_referencia = referencia["clave"]

    lat_turista    = ubicacion.get("lat", PUNTO_POR_DEFECTO["lat"])
    lon_turista    = ubicacion.get("lon", PUNTO_POR_DEFECTO["lon"])
    nombre_origen  = ubicacion.get("nombre", PUNTO_POR_DEFECTO["nombre"])
    plantilla_ref  = (
        _REFERENCIA_INDICADA if ubicacion.get("origen") == "mensaje"
        else _REFERENCIA_POR_DEFECTO
    )

    logger.info(
        "[GeoAgent] Punto de referencia: '%s' (lat=%.4f, lon=%.4f, origen=%s)",
        nombre_origen, lat_turista, lon_turista, ubicacion.get("origen", "defecto"),
    )

    # -- 5. Recuperación geo-semántica desde ChromaDB -----------------------
    # NOTA: No se aplica filtro de metadatos por precio porque 'rango_precio'
    # está embebido en el texto del chunk, no indexado como metadato separado.
    # La búsqueda semántica ya tiene en cuenta el precio al comparar embeddings.
    try:
        chunks = buscar_por_cercania(
            query_texto      = consulta,
            lat_origen       = lat_turista,
            lon_origen       = lon_turista,
            tipo_entidad     = tipo_entidad,
            # Huecos de sobra para poder descartar después el propio punto de
            # referencia y todo lo ya recomendado sin quedarse corto.
            top_n            = _TOP_N_RESULTADOS + 1 + len(ya_mostrados),
            modo             = "geografico",
            # En modo geográfico el filtro 'where={tipo}' de ChromaDB ya
            # garantiza que los resultados son del tipo correcto (restaurante,
            # hotel o lugar). El umbral semántico NO aplica aquí: para una
            # query corta como "un restaurante barato" la similitud coseno
            # con descripciones específicas puede ser legítimamente baja
            # (~0.2), y un umbral de 0.35 descartaría TODOS los candidatos.
            umbral_similitud = 0.0,
            top_k_candidatos = _TOP_K_CANDIDATOS,
        )
        logger.info("[GeoAgent] Resultados recuperados: %d", len(chunks))

    except Exception as exc:
        logger.error("[GeoAgent] Error en búsqueda ChromaDB: %s", exc)
        chunks = []

    # El punto de referencia no es una recomendación: recomendarle los Baños
    # Árabes a quien pregunta qué visitar cerca de los Baños Árabes sobra, y a
    # cero metros de distancia además queda raro. Lo ya recomendado se descarta
    # por el mismo motivo cuando el turista pide más opciones: si le vuelven a
    # salir los mismos cinco, la única forma que tiene el modelo de obedecer es
    # inventarse otros.
    descartar = ya_mostrados | ({clave_referencia} if clave_referencia else set())

    if descartar:
        chunks = [
            chunk for chunk in chunks
            if normalizar_nombre_entidad(chunk["nombre"]) not in descartar
        ]

    chunks = chunks[:_TOP_N_RESULTADOS]

    # -- Fallback honesto: si no hay ningún candidato relevante, no --------
    # -- invocamos al LLM con un contexto vacío (eso es lo que le da pie  --
    # -- a "inventarse" un restaurante que suena plausible).              --
    if not chunks:
        logger.warning(
            "[GeoAgent] Sin resultados relevantes. Respondiendo sin invocar al LLM."
        )
        if ya_mostrados:
            # Agotar la lista es un final legítimo, y hay que decirlo: es
            # justo el momento en el que el modelo se ponía a inventar.
            mensaje_sin_datos = _MENSAJE_SIN_MAS_OPCIONES.format(
                tipo_etiqueta = tipo_etiqueta,
                cuantos       = len(ya_mostrados),
                nombre        = nombre_origen,
            )
        else:
            mensaje_sin_datos = (
                f"No he encontrado {tipo_etiqueta} que encajen con tu petición en mi "
                "base de datos de Jaén. ¿Puedes darme más detalles (otra zona, otro "
                "tipo de precio o de cocina) para intentarlo de nuevo?"
            )
        return {
            "contexto_recuperado":  [],
            "ubicacion_actual":     ubicacion,
            "ultimo_tipo_geo":      tipo_entidad,
            "ultima_consulta_geo":  consulta,
            "sitios_recomendados":  sorted(ya_mostrados),
            "messages":             [AIMessage(content=mensaje_sin_datos)],
        }

    # -- 6. Preparar contexto enriquecido con distancias reales -------------
    contexto_texto = _formatear_contexto_geo(chunks)
    textos_chunks  = [chunk["texto"] for chunk in chunks]

    # -- 7. Instanciar el LLM configurado como conserje GPS -----------------
    llm = ChatOpenAI(
        model      = _MODEL_CHAT,
        base_url   = os.getenv("URL_ALEMANIA"),
        api_key    = os.getenv("TOKEN"),
        temperature= 0.2,      # Respuestas reproducibles y fieles al contexto
        max_tokens = 1024,
        timeout    = 120,
    )

    # -- 8. Construir prompt del sistema con el contexto geolocalizado -------
    system_message = SystemMessage(
        content=_SYSTEM_PROMPT_GEO.format(
            tipo_etiqueta     = tipo_etiqueta,
            punto_referencia  = plantilla_ref.format(nombre=nombre_origen),
            contexto          = contexto_texto,
        )
    )

    # Solo los mensajes DEL TURISTA, nunca las respuestas propias.
    #
    # Es la misma lección que ya obligó a cambiar el planificador de
    # itinerarios: Apertus-8B imita lo que ve. Con sus recomendaciones
    # anteriores en el historial, seguía sirviéndolas aunque el CONTEXTO
    # trajera otras; y cuando una de esas respuestas anteriores contenía
    # sitios inventados, los reciclaba turno tras turno. En la conversación
    # que destapó esto, "La Taberna del Bulevar" nació en el segundo turno y
    # reapareció en el quinto, ya como recomendación cercana a la Cervecería
    # Conde Duque, que está a 2 km del Bulevar.
    #
    # Todo lo que el nodo necesita recordar (zona, tipo y sitios ya
    # recomendados) viaja por el estado, no por la prosa del historial.
    # Un mensaje que no pide nada —porque pide más de lo mismo, o porque es
    # solo el nombre de una zona— se sustituye por la petición ya explícita.
    if pide_mas or _es_mensaje_sin_peticion(texto_sin_referencia):
        logger.info(
            "[GeoAgent] Mensaje sin petición explícita; se reescribe para el LLM."
        )
        mensajes_recientes = [HumanMessage(content=_PETICION_REESCRITA.format(
            tipo_etiqueta = tipo_etiqueta,
            nombre        = nombre_origen,
        ))]
    else:
        mensajes_recientes = [
            mensaje for mensaje in state["messages"]
            if isinstance(mensaje, HumanMessage)
        ][-_HISTORIAL_TURISTA:]

    mensajes_para_llm = [system_message] + mensajes_recientes

    # -- 9. Invocar el LLM y capturar la respuesta --------------------------
    try:
        respuesta_llm        = llm.invoke(mensajes_para_llm)
        contenido_respuesta  = respuesta_llm.content

    except Exception as exc:
        logger.error("[GeoAgent] Error al invocar el LLM: %s", exc)
        contenido_respuesta = (
            "Lo siento, ha ocurrido un problema técnico al generar las "
            "recomendaciones. Por favor, inténtalo de nuevo en un momento."
        )

    logger.info(
        "[GeoAgent] Respuesta generada (%d caracteres).", len(contenido_respuesta)
    )

    # -- 10. Devolver únicamente los campos modificados del estado -----------
    # 'ubicacion_actual' se devuelve SIEMPRE, también cuando no ha cambiado.
    # Hasta ahora ningún nodo del grafo la escribía nunca: nacía en
    # 'estado_inicial()' con la Plaza de Santa María y se quedaba ahí toda la
    # conversación, así que el turista podía nombrar la zona que quisiera y las
    # distancias seguían saliendo desde la Catedral.
    # 'sitios_recomendados' acumula lo enseñado mientras el turista siga
    # pidiendo más, y se reinicia con cada pregunta nueva.
    recomendados = ya_mostrados | {
        normalizar_nombre_entidad(chunk["nombre"]) for chunk in chunks
    }

    return {
        "contexto_recuperado":  textos_chunks,
        "ubicacion_actual":     ubicacion,
        "ultimo_tipo_geo":      tipo_entidad,
        "ultima_consulta_geo":  consulta,
        "sitios_recomendados":  sorted(recomendados),
        "messages":             [AIMessage(content=contenido_respuesta)],
    }