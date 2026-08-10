"""
services/edicion_itinerario.py
===============================
Detección de peticiones de EDICIÓN sobre un itinerario ya generado.

Por qué existe
--------------
Tres puntos del sistema necesitan responder a la misma pregunta: si el turista
está pidiendo cambiar algo de un plan que ya tiene delante.

  - El ROUTER, para no confundir "cámbialo por otro restaurante" con una
    petición de recomendación. Medido sobre tres formas de pedir lo mismo, las
    tres se enrutaban al agente geo, que contestaba con una lista de sitios
    cercanos y dejaba el plan intacto:

        "No quiero comer en la espuela, cambialo por otro restaurante" -> geo
        "Cambia La Espuela por otro restaurante"                       -> geo
        "No me convence el Mercado de San Francisco, cambialo"         -> geo

    Lo que salvaba a "quita La Espuela DEL PLAN" era la palabra 'plan'. El
    router clasifica leyendo solo el texto, así que sin saber que hay un
    itinerario abierto no puede distinguir las dos cosas.

  - El PLANIFICADOR, para resolver la sustitución sin llamar al modelo.
  - El VALIDADOR, para no reponer la parada que se acaba de rechazar.

Tener la lista de expresiones en un solo sitio evita que las tres se
desincronicen.
"""

import re
import unicodedata

from services.motor_busqueda_geo import normalizar_nombre_entidad

# Expresiones con las que el turista rechaza una parada concreta. Si aparecen
# junto al nombre de un sitio, ese sitio no debe seguir en el plan.
PALABRAS_RECHAZO: tuple[str, ...] = (
    "no me convence", "no me gusta", "no quiero", "quita", "quitar",
    "elimina", "eliminar", "borra", "borrar", "cambia", "cambiar",
    "modifica", "modificar", "sustituye", "sustituir", "reemplaza",
    "reemplazar", "otra cosa", "otro sitio", "prefiero no",
)

# Palabras vacías que no sirven para identificar de qué sitio se habla.
_SIN_CONTENIDO: frozenset[str] = frozenset({
    "del", "las", "los", "una", "unos", "unas", "para", "por", "con",
    "que", "este", "esta", "esos", "esas", "otro", "otra", "jaen",
})

# Longitud mínima de una palabra para considerarla distintiva.
_MIN_LONGITUD = 4


def sin_acentos(texto: str) -> str:
    """
    Devuelve el texto en minúsculas y sin tildes.

    Parámetros
    ----------
    texto : str  Texto de entrada.

    Retorna
    -------
    str  Texto normalizado.
    """
    return "".join(
        c for c in unicodedata.normalize("NFD", (texto or "").lower())
        if unicodedata.category(c) != "Mn"
    )


def menciona_rechazo(texto: str) -> bool:
    """
    Indica si el mensaje contiene una expresión de rechazo o cambio.

    Parámetros
    ----------
    texto : str  Mensaje del turista.

    Retorna
    -------
    bool  True si pide quitar, cambiar o sustituir algo.
    """
    limpio = sin_acentos(texto)
    return any(palabra in limpio for palabra in PALABRAS_RECHAZO)


def _palabras_con_contenido(texto: str) -> set[str]:
    """Extrae las palabras largas y distintivas de un texto."""
    return {
        palabra
        for palabra in re.findall(r"\b\w+\b", sin_acentos(texto))
        if len(palabra) >= _MIN_LONGITUD and palabra not in _SIN_CONTENIDO
    }


def parada_rechazada(texto: str, nombres: list[str]) -> str | None:
    """
    Localiza cuál de las paradas del plan quiere quitar el turista.

    Se exige que el mensaje contenga una expresión de rechazo Y que apunte a
    UNA sola parada. Si nombra varias, o si no se reconoce ninguna, se
    devuelve None y la petición sigue su curso normal por el modelo: es
    preferible no adivinar a quitar la parada equivocada.

    Parámetros
    ----------
    texto   : str        Mensaje del turista.
    nombres : list[str]  Nombres de las paradas que hay en el plan.

    Retorna
    -------
    str | None  El nombre, tal y como figura en el plan, o None.
    """
    if not texto or not nombres or not menciona_rechazo(texto):
        return None

    # "Cambia La Espuela POR La Maestra": lo que va detrás del 'por' es el
    # sustituto que el turista quiere, no lo que rechaza. Se recorta ahí para
    # no acabar quitando justo el sitio que ha pedido.
    limpio = sin_acentos(texto)
    corte = limpio.rfind(" por ")
    if corte != -1:
        limpio = limpio[:corte]

    palabras_mensaje = _palabras_con_contenido(limpio)
    if not palabras_mensaje:
        return None

    mejor: list[str] = []
    max_coincidencias = 0

    for nombre in nombres:
        clave = normalizar_nombre_entidad(nombre)
        palabras_nombre = _palabras_con_contenido(clave)
        if not palabras_nombre:
            continue

        coincidencias = len(palabras_nombre & palabras_mensaje)
        if coincidencias == 0:
            continue

        if coincidencias > max_coincidencias:
            max_coincidencias = coincidencias
            mejor = [nombre]
        elif coincidencias == max_coincidencias:
            mejor.append(nombre)

    # Empate entre dos paradas distintas: no se adivina.
    if len(mejor) != 1:
        return None

    return mejor[0]


def nombres_del_plan(itinerario: dict) -> list[str]:
    """
    Devuelve los nombres de todas las paradas de un itinerario.

    Parámetros
    ----------
    itinerario : dict  Plan con la forma {destino, dias: {dia: [actividades]}}.

    Retorna
    -------
    list[str]  Nombres, en el orden en que aparecen.
    """
    nombres: list[str] = []
    for actividades in (itinerario.get("dias") or {}).values():
        for actividad in actividades or []:
            nombre = (actividad or {}).get("nombre", "")
            if nombre:
                nombres.append(nombre)
    return nombres


def quitar_parada(itinerario: dict, nombre: str) -> dict:
    """
    Devuelve una copia del itinerario sin la parada indicada.

    Parámetros
    ----------
    itinerario : dict  Plan original.
    nombre     : str   Nombre exacto de la parada a retirar.

    Retorna
    -------
    dict  Plan sin esa parada. El original no se toca.
    """
    dias_nuevos: dict[str, list] = {}
    for dia, actividades in (itinerario.get("dias") or {}).items():
        dias_nuevos[dia] = [
            a for a in (actividades or []) if (a or {}).get("nombre") != nombre
        ]

    nuevo = dict(itinerario)
    nuevo["dias"] = dias_nuevos
    return nuevo
