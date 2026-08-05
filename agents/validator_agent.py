"""
agents/validator_agent.py
=========================
Nodo 5 del grafo LangGraph: Agente Validador de Itinerarios.

Se ejecuta siempre después del planificador ('itinerary → validator → END') y
actúa como una red de seguridad DETERMINISTA sobre el plan que ha generado el
LLM.

Por qué existe:
---------------
El planificador funciona con un modelo de 8B parámetros (Apertus-8B). Se
comprobó empíricamente que ignora de forma sistemática las reglas de
composición del prompt, por muchas veces que se le repitan: genera hasta seis
comidas en un mismo día, sitúa los almuerzos a las 10:30 o a las 18:00, repite
el mismo restaurante tres veces y coloca el hotel pisando la franja de la cena.

Esas restricciones son verificables con reglas exactas, así que no tiene
sentido delegarlas en el modelo. Este nodo las IMPONE sobre la salida ya
generada. Es, además, el argumento de fondo de la arquitectura multi-agente:
un pipeline RAG de una sola llamada no tiene dónde intercalar una comprobación
determinista como esta.

Qué garantiza (invariantes de salida):
--------------------------------------
  1. Como máximo dos comidas por día, en franjas españolas
     (almuerzo 14:00-15:30, cena 21:00-22:30).
  2. Ninguna entidad repetida en todo el itinerario.
  3. Como máximo un hotel por día, siempre como última actividad.
  4. Cada día tiene más visitas que comidas.
  5. Las actividades quedan ordenadas cronológicamente.
  6. Los campos 'advertencia' y 'mensaje_horario' se rellenan comprobando el
     horario de apertura real contra los chunks recuperados.

Dependencias:
-------------
  - services.restricciones_tiempo (verificar_apertura)
  - services.motor_busqueda_geo   (normalizar_nombre_entidad)
"""

import logging
import re
import unicodedata

from langchain_core.messages import HumanMessage

from services.geo_utils import calcular_distancia_haversine
from services.limpieza_texto import limpiar_texto_chunk
from services.motor_busqueda_geo import (
    buscar_coordenadas,
    construir_mapa_coordenadas,
    normalizar_nombre_entidad,
)
from services.restricciones_tiempo import verificar_apertura

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Configuración de las franjas españolas
# ---------------------------------------------------------------------------

# (inicio, fin) de cada comida, en minutos desde medianoche.
_FRANJA_ALMUERZO = (14 * 60, 15 * 60 + 30)
_FRANJA_CENA     = (21 * 60, 22 * 60 + 30)

# Duración por defecto de cada tipo de parada, en minutos.
_DURACION_POR_TIPO = {
    "lugar":       90,
    "restaurante": 90,
    "hotel":       60,
}

# Margen entre paradas consecutivas: desplazamiento a pie más holgura.
_MINUTOS_TRASLADO = 30

# Composición objetivo de un día completo. _VISITAS_POR_DIA coincide con lo que
# cabe de verdad en la jornada según el reparto horario (2 por la mañana y 2 por
# la tarde), así que no genera visitas que luego haya que descartar.
_VISITAS_POR_DIA = 4
_COMIDAS_POR_DIA = 2

# Ventana en la que se pueden colocar VISITAS.
_INICIO_JORNADA = 9 * 60           # 09:00
_FIN_JORNADA    = 20 * 60 + 30     # 20:30, antes de la franja de cena

# Final del día a todos los efectos (cena y alojamiento incluidos). No debe
# confundirse con _FIN_JORNADA: usar aquel para decidir si cabía la cena la
# excluía siempre, porque la cena empieza a las 21:00 y aquel acaba a las 20:30.
_FIN_DIA = 23 * 60 + 59

# El hotel es el cierre del día, nunca una actividad turística intermedia.
_HORA_HOTEL = 23 * 60

_PATRON_HORA = re.compile(r"(\d{1,2}):(\d{2})")

# Franjas del día en lenguaje corriente, en minutos desde medianoche.
# Se interpretan distinto según se hable de LLEGAR o de IRSE: "por la tarde"
# como llegada significa "a partir de las 16:00", y como salida "hasta las
# 18:00". El planificador ignora estas indicaciones y arranca siempre el plan
# a las 09:00, así que la corrección se hace aquí.
_FRANJAS_LLEGADA: tuple[tuple[str, int], ...] = (
    ("primera hora",     8 * 60),
    ("por la manana",    9 * 60),
    ("al mediodia",     13 * 60),
    ("a mediodia",      13 * 60),
    ("despues de comer",16 * 60),
    ("tras comer",      16 * 60),
    ("por la tarde",    16 * 60),
    ("por la noche",    20 * 60),
)

_FRANJAS_SALIDA: tuple[tuple[str, int], ...] = (
    ("primera hora",     9 * 60),
    ("por la manana",   12 * 60),
    ("al mediodia",     14 * 60),
    ("a mediodia",      14 * 60),
    ("despues de comer",16 * 60),
    ("por la tarde",    18 * 60),
    ("por la noche",    22 * 60),
)

# Verbos con los que se introduce cada extremo del viaje.
_VERBOS_LLEGADA = ("llego", "llegamos", "llegada", "aterrizo", "aterrizamos", "entro")
_VERBOS_SALIDA  = ("me voy", "nos vamos", "salgo", "salimos", "vuelvo", "volvemos",
                   "regreso", "regresamos", "me marcho", "nos marchamos", "salida")

# Expresiones con las que el turista rechaza una parada concreta. Si aparecen
# junto al nombre de un sitio, ese sitio no debe volver al plan.
_PALABRAS_RECHAZO: tuple[str, ...] = (
    "no me convence", "no me gusta", "no quiero", "quita", "quitar",
    "elimina", "eliminar", "borra", "borrar", "cambia", "cambiar",
    "modifica", "modificar", "sustituye", "sustituir", "reemplaza",
    "reemplazar", "otra cosa", "otro sitio", "prefiero no",
)

# Palabras con las que el turista pide alojamiento de forma explícita.
_PALABRAS_ALOJAMIENTO: tuple[str, ...] = (
    "hotel", "hoteles", "alojamiento", "alojarme", "alojarnos", "dormir",
    "hospedar", "hostal", "apartamento", "quedarme", "quedarnos", "pernoctar",
)

# Marcas de que un chunk habla realmente del horario de apertura.
_INDICIOS_HORARIO = ("horario", "abierto", "abre", "cierra", "cerrado", "abre de")


def _tiene_datos_horario(chunk: str) -> bool:
    """Indica si un chunk contiene información de horario aprovechable."""
    texto = chunk.lower()
    return any(marca in texto for marca in _INDICIOS_HORARIO) and bool(
        _PATRON_HORA.search(texto)
    )


# ---------------------------------------------------------------------------
# Utilidades de tiempo
# ---------------------------------------------------------------------------

def _a_minutos(hora_texto: str) -> int | None:
    """
    Convierte la hora de inicio de una franja "HH:MM - HH:MM" a minutos.

    Parámetros
    ----------
    hora_texto : str  Franja horaria tal como la generó el LLM.

    Retorna
    -------
    int | None  Minutos desde medianoche, o None si no se pudo interpretar.
    """
    if not hora_texto:
        return None
    coincidencia = _PATRON_HORA.search(hora_texto)
    if not coincidencia:
        return None
    horas, minutos = int(coincidencia.group(1)), int(coincidencia.group(2))
    if not (0 <= horas < 24 and 0 <= minutos < 60):
        return None
    return horas * 60 + minutos


def _a_texto(inicio_min: int, duracion_min: int) -> str:
    """
    Construye la franja "HH:MM - HH:MM" a partir de inicio y duración.

    Si la franja cruza medianoche (el caso del hotel, que entra a las 23:00)
    la hora de fin se expresa como "00:00" en lugar de recortarla a 23:59.
    """
    fin_min = (inicio_min + duracion_min) % (24 * 60)
    return (
        f"{inicio_min // 60:02d}:{inicio_min % 60:02d} - "
        f"{fin_min // 60:02d}:{fin_min % 60:02d}"
    )


def _hora_inicio(actividad: dict) -> str:
    """Devuelve solo la hora de inicio ("HH:MM") de una actividad."""
    coincidencia = _PATRON_HORA.search(actividad.get("hora", "") or "")
    return coincidencia.group(0) if coincidencia else "09:00"


# ---------------------------------------------------------------------------
# Reglas de composición
# ---------------------------------------------------------------------------

def _seleccionar_comidas(
    comidas: list[dict],
    admite_almuerzo: bool = True,
    admite_cena: bool = True,
) -> list[dict]:
    """
    Reduce las comidas de un día a un almuerzo y una cena distintos.

    Se conservan las dos que menos haya que mover: la más cercana a la franja
    de almuerzo y la más cercana a la de cena. El resto se descarta, porque el
    modelo las añade para rellenar hueco, no porque el turista las pida.

    La selección exige entidades DISTINTAS: el planificador tiende a proponer
    el mismo restaurante para comer y para cenar, y sin este control la
    deduplicación posterior se llevaba por delante la cena entera.

    Parámetros
    ----------
    comidas : list[dict]  Actividades de tipo 'restaurante' de un mismo día.

    Retorna
    -------
    list[dict]  Como mucho dos comidas, con la franja horaria corregida.
    """
    if not comidas:
        return []

    def distancia_a(franja: tuple[int, int], actividad: dict) -> int:
        minutos = _a_minutos(actividad.get("hora", ""))
        if minutos is None:
            return 10**6
        inicio, fin = franja
        if inicio <= minutos <= fin:
            return 0
        return min(abs(minutos - inicio), abs(minutos - fin))

    # Una sola candidata por entidad: se queda la primera aparición.
    restantes: list[dict] = []
    vistas: set[str] = set()
    for comida in comidas:
        clave = normalizar_nombre_entidad(comida.get("nombre", ""))
        if clave in vistas:
            continue
        vistas.add(clave)
        restantes.append(comida)

    seleccion: list[dict] = []

    franjas = []
    if admite_almuerzo:
        franjas.append(_FRANJA_ALMUERZO)
    if admite_cena:
        franjas.append(_FRANJA_CENA)

    for franja in franjas:
        if not restantes:
            break
        elegida = min(restantes, key=lambda a: distancia_a(franja, a))
        restantes.remove(elegida)
        elegida = dict(elegida)
        elegida["hora"] = _a_texto(franja[0], _DURACION_POR_TIPO["restaurante"])
        seleccion.append(elegida)

    return seleccion


def _repartir_visitas(
    visitas: list[dict],
    hay_almuerzo: bool,
    hay_cena: bool,
    inicio_dia: int = _INICIO_JORNADA,
    fin_dia: int = _FIN_DIA,
) -> tuple[list[dict], int]:
    """
    Reprograma las visitas en los huecos libres alrededor de las comidas.

    El planificador asigna horas solapadas (una visita de 13:30 a 14:30 y un
    almuerzo de 14:00 a 15:30 en el mismo día). Como las comidas van a franja
    fija, las visitas se recolocan en los dos bloques disponibles: mañana
    hasta el almuerzo y tarde entre el almuerzo y la cena.

    Las visitas que no caben se descartan: un día con ocho monumentos no es
    un plan realizable a pie, y es preferible recortar a encajar a la fuerza.

    Parámetros
    ----------
    visitas      : list[dict]  Actividades de tipo 'lugar' del día.
    hay_almuerzo : bool        Si el día tiene almuerzo programado.
    hay_cena     : bool        Si el día tiene cena programada.
    inicio_dia   : int         Minuto a partir del cual se puede programar.
    fin_dia      : int         Minuto hasta el que se puede programar.

    Retorna
    -------
    tuple[list[dict], int]  Visitas recolocadas y número de descartes.
    """
    duracion = _DURACION_POR_TIPO["lugar"]
    traslado = _MINUTOS_TRASLADO

    # Los bloques se recortan a la ventana del día: si el turista llega por la
    # tarde no hay bloque de mañana, y si se va pronto no hay bloque de tarde.
    fin_manana = _FRANJA_ALMUERZO[0] if hay_almuerzo else _FRANJA_CENA[0]
    tope_visitas = min(fin_dia, _FIN_JORNADA)
    bloques: list[tuple[int, int]] = [
        (max(inicio_dia, _INICIO_JORNADA), min(fin_manana, tope_visitas)),
    ]
    if hay_almuerzo:
        # Tarde: desde que termina el almuerzo hasta la cena (o el fin del día).
        inicio_tarde = _FRANJA_ALMUERZO[0] + _DURACION_POR_TIPO["restaurante"] + traslado
        fin_tarde = _FRANJA_CENA[0] if hay_cena else _FIN_JORNADA
        bloques.append((max(inicio_tarde, inicio_dia), min(fin_tarde, tope_visitas)))

    bloques = [(i, f) for i, f in bloques if f - i >= duracion]

    colocadas: list[dict] = []
    pendientes = list(visitas)

    for inicio_bloque, fin_bloque in bloques:
        instante = inicio_bloque
        while pendientes and instante + duracion <= fin_bloque:
            visita = dict(pendientes.pop(0))
            visita["hora"] = _a_texto(instante, duracion)
            colocadas.append(visita)
            instante += duracion + traslado

    return colocadas, len(pendientes)


def _completar_dia(
    actividades: list[dict],
    candidatos: list[dict],
    usados: set[str],
    excluidas: set[str] | None = None,
) -> tuple[list[dict], int]:
    """
    Rellena un día escaso con entidades recuperadas que el LLM no aprovechó.

    El planificador usa 2 de los 15 lugares que se le ofrecen, así que sin
    este paso las reglas de composición se aplicaban por recorte y dejaban
    días con una sola visita. Aquí se completa hasta la capacidad real del
    día antes de recortar nada.

    Solo se añaden entidades que vienen del RAG y que no se han usado todavía
    en ningún día: nunca se inventa nada.

    Parámetros
    ----------
    actividades : list[dict]  Actividades del día tras la deduplicación.
    candidatos  : list[dict]  Entidades recuperadas {nombre, tipo, texto}.
    usados      : set[str]    Claves canónicas ya colocadas en el itinerario.
                              Se actualiza in situ.
    excluidas   : set[str]    Claves que el turista ha rechazado y que, por
                              tanto, no deben reponerse aunque haya hueco.

    Retorna
    -------
    tuple[list[dict], int]  Actividades del día y número de altas añadidas.
    """
    visitas = sum(1 for a in actividades if a.get("tipo") == "lugar")
    comidas = sum(1 for a in actividades if a.get("tipo") == "restaurante")

    faltan = {
        "lugar":       max(0, _VISITAS_POR_DIA - visitas),
        "restaurante": max(0, _COMIDAS_POR_DIA - comidas),
    }

    anadidas = 0
    completadas = list(actividades)

    for tipo, pendientes in faltan.items():
        for candidato in candidatos:
            if pendientes <= 0:
                break
            if candidato.get("tipo") != tipo:
                continue

            clave = normalizar_nombre_entidad(candidato.get("nombre", ""))
            if not clave or clave in usados or clave in (excluidas or set()):
                continue

            usados.add(clave)
            completadas.append({
                "hora":        "",          # la asigna el reparto horario
                "tipo":        tipo,
                "nombre":      candidato.get("nombre", ""),
                "descripcion": _resumir(candidato.get("texto", "")),
                "distancia_desde_anterior_km": 0.0,
                "advertencia":     False,
                "mensaje_horario": "",
            })
            pendientes -= 1
            anadidas   += 1

    return completadas, anadidas


def _resumir(texto: str, max_caracteres: int = 220) -> str:
    """
    Recorta el texto de un chunk a una descripción breve y legible.

    Delega en 'services.limpieza_texto', que es donde vive la conversión a
    prosa. Antes esta función solo quitaba la cabecera "Lugar: <nombre>.", y
    la línea de tiempo del itinerario acababa mostrando al turista el volcado
    literal del scraper: "Características: ['Tipos de cocina', 'Italiana,
    Pizza, Mediterránea', 'Tipos de comidas', 'Cenas', '€€ - €€€'…". El agente
    geo ya limpiaba todo eso, pero la limpieza vivía dentro de él y aquí no
    llegaba.

    Parámetros
    ----------
    texto          : str  Texto del chunk tal como está en ChromaDB.
    max_caracteres : int  Longitud máxima de la descripción.

    Retorna
    -------
    str  Descripción en prosa, lista para la ficha de la parada.
    """
    return limpiar_texto_chunk(texto, max_caracteres=max_caracteres)


def _reconstruir_dia(
    actividades: list[dict],
    inicio_dia: int = _INICIO_JORNADA,
    fin_dia: int = _FIN_DIA,
) -> tuple[list[dict], list[str]]:
    """
    Aplica todas las reglas de composición a las actividades de un día.

    Parámetros
    ----------
    actividades : list[dict]  Actividades tal como las generó el LLM.
    inicio_dia  : int         Minuto a partir del cual empieza la jornada.
                              Distinto de 09:00 cuando el turista llega tarde.
    fin_dia     : int         Minuto en el que termina la jornada.

    Retorna
    -------
    tuple[list[dict], list[str]]
        - Actividades corregidas y ordenadas cronológicamente.
        - Lista de correcciones aplicadas (para el log y la memoria).
    """
    correcciones: list[str] = []

    visitas = [a for a in actividades if a.get("tipo") == "lugar"]
    comidas = [a for a in actividades if a.get("tipo") == "restaurante"]
    hoteles = [a for a in actividades if a.get("tipo") == "hotel"]

    # -- Regla 1: como mucho dos comidas distintas, en franja española ------
    # Solo caben las que entren en la ventana del día: quien llega después de
    # comer no almuerza ese día, y quien se va por la tarde no cena.
    admite_almuerzo = inicio_dia <= _FRANJA_ALMUERZO[0] and fin_dia >= _FRANJA_ALMUERZO[1]
    admite_cena     = inicio_dia <= _FRANJA_CENA[0]     and fin_dia >= _FRANJA_CENA[0]

    comidas_ok = _seleccionar_comidas(comidas, admite_almuerzo, admite_cena)
    if len(comidas) > len(comidas_ok):
        correcciones.append(f"{len(comidas)} comidas reducidas a {len(comidas_ok)}")

    hay_almuerzo = any(_a_minutos(c["hora"]) == _FRANJA_ALMUERZO[0] for c in comidas_ok)
    hay_cena     = any(_a_minutos(c["hora"]) == _FRANJA_CENA[0]     for c in comidas_ok)

    # -- Regla 5: reprogramar las visitas para que no solapen ---------------
    visitas_ok, descartadas = _repartir_visitas(
        visitas, hay_almuerzo, hay_cena, inicio_dia, fin_dia
    )
    if descartadas:
        correcciones.append(f"{descartadas} visita(s) descartadas por falta de hueco")

    # -- Regla 4: más visitas que comidas ----------------------------------
    # Si no hay visitas suficientes se recorta la cena antes que inventar nada:
    # es preferible un día más corto que un día que solo consiste en comer.
    while comidas_ok and len(visitas_ok) <= len(comidas_ok):
        comidas_ok.pop()
        correcciones.append("comida eliminada por exceso frente a las visitas")

    # -- Regla 3: un solo hotel, y como cierre del día ----------------------
    hotel_ok: list[dict] = []
    if hoteles:
        hotel = dict(hoteles[0])
        hotel["hora"] = _a_texto(_HORA_HOTEL, _DURACION_POR_TIPO["hotel"])
        hotel_ok = [hotel]
        if len(hoteles) > 1:
            correcciones.append(f"{len(hoteles)} hoteles reducidos a 1")

    # -- Orden cronológico final -------------------------------------------
    cuerpo = visitas_ok + comidas_ok
    cuerpo.sort(key=lambda a: _a_minutos(a.get("hora", "")) or 0)

    return cuerpo + hotel_ok, correcciones


def _pide_alojamiento(messages: list) -> bool:
    """
    Indica si el turista ha pedido alojamiento de forma explícita.

    Se mira el último mensaje humano del historial. Sirve para decidir si el
    plan debe incluir hotel cuando el modelo lo ha omitido pese a pedírselo.
    """
    for mensaje in reversed(messages or []):
        contenido = getattr(mensaje, "content", None)
        if isinstance(mensaje, HumanMessage) or (
            contenido and getattr(mensaje, "type", "") == "human"
        ):
            texto = str(contenido or "").lower()
            return any(palabra in texto for palabra in _PALABRAS_ALOJAMIENTO)
    return False


def _sin_acentos(texto: str) -> str:
    """Devuelve el texto en minúsculas y sin tildes."""
    return "".join(
        c for c in unicodedata.normalize("NFD", (texto or "").lower())
        if unicodedata.category(c) != "Mn"
    )


def _detectar_llegada_y_salida(messages: list) -> tuple[int | None, int | None]:
    """
    Extrae a qué hora empieza el primer día y termina el último.

    El turista suele acotar el viaje en la propia petición ("llego el viernes
    por la tarde y me voy el domingo por la tarde"). El planificador no hace
    caso y monta los tres días completos de 09:00 a 23:00, así que la primera
    mañana aparecía ocupada cuando el turista ni siquiera había llegado.

    Se busca la franja mencionada DESPUÉS del verbo de llegada y del de
    salida, para no confundirlas entre sí. También se admite una hora
    explícita ("llego a las 16:30").

    Parámetros
    ----------
    messages : list  Historial del grafo.

    Retorna
    -------
    tuple[int | None, int | None]
        Minutos de inicio del primer día y de fin del último. None cuando el
        turista no lo ha indicado, en cuyo caso se usa la jornada completa.
    """
    texto = ""
    for mensaje in reversed(messages or []):
        if isinstance(mensaje, HumanMessage):
            texto = _sin_acentos(str(mensaje.content or ""))
            break
    if not texto:
        return None, None

    def _tramo(verbos: tuple[str, ...]) -> str:
        """Trozo de frase que sigue al primer verbo encontrado."""
        posiciones = [texto.find(v) for v in verbos if texto.find(v) != -1]
        if not posiciones:
            return ""
        inicio = min(posiciones)
        # Se corta al llegar al otro extremo del viaje, si aparece después.
        otros = _VERBOS_SALIDA if verbos is _VERBOS_LLEGADA else _VERBOS_LLEGADA
        cortes = [texto.find(v, inicio + 1) for v in otros if texto.find(v, inicio + 1) != -1]
        return texto[inicio:min(cortes)] if cortes else texto[inicio:]

    def _hora(tramo: str, franjas: tuple[tuple[str, int], ...]) -> int | None:
        if not tramo:
            return None
        explicita = re.search(r"a las (\d{1,2})(?::(\d{2}))?", tramo)
        if explicita:
            horas = int(explicita.group(1))
            minutos = int(explicita.group(2) or 0)
            if 0 <= horas < 24 and 0 <= minutos < 60:
                return horas * 60 + minutos
        for expresion, valor in franjas:
            if expresion in tramo:
                return valor
        return None

    return (
        _hora(_tramo(_VERBOS_LLEGADA), _FRANJAS_LLEGADA),
        _hora(_tramo(_VERBOS_SALIDA),  _FRANJAS_SALIDA),
    )


def _entidades_rechazadas(messages: list, candidatos: list[dict]) -> set[str]:
    """
    Devuelve las entidades que el turista acaba de rechazar por su nombre.

    Sin esto, pedir "no me convence el Mercado de San Francisco, cámbialo" no
    servía de nada: el planificador lo quitaba correctamente, pero al quedar
    el día con una visita menos '_completar_dia' lo veía como un hueco y
    volvía a colocar ese mismo sitio, porque figuraba entre los candidatos
    recuperados y ya no estaba "usado".

    Solo se consideran rechazos cuando el mensaje incluye además una expresión
    de rechazo. Así "añade el Mercado de San Francisco" sigue funcionando: ahí
    el turista nombra el sitio, pero para pedirlo, no para descartarlo.

    Parámetros
    ----------
    messages   : list        Historial del grafo.
    candidatos : list[dict]  Entidades recuperadas {nombre, ...}.

    Retorna
    -------
    set[str]  Claves canónicas de las entidades que no deben reponerse.
    """
    texto = ""
    for mensaje in reversed(messages or []):
        if isinstance(mensaje, HumanMessage):
            texto = _sin_acentos(str(mensaje.content or ""))
            break

    if not texto or not any(p in texto for p in _PALABRAS_RECHAZO):
        return set()

    # "Cambia el Mercado POR el Castillo": lo que va detrás del 'por' es el
    # sustituto que el turista QUIERE, no algo que rechace. Se recorta ahí para
    # no excluir justo el sitio que ha pedido.
    corte = texto.rfind(" por ")
    if corte != -1:
        texto = texto[:corte]

    tokens_mensaje = set(re.findall(r"\b\w+\b", texto))
    rechazadas: set[str] = set()

    for candidato in candidatos:
        nombre = candidato.get("nombre", "")
        if not nombre:
            continue

        # Coincidencia literal ("Mercado de San Francisco" tal cual)...
        if _sin_acentos(nombre) in texto:
            rechazadas.add(normalizar_nombre_entidad(nombre))
            continue

        # ...o todas las palabras con contenido del nombre presentes, que cubre
        # las diferencias de artículos y preposiciones al escribirlo.
        clave = normalizar_nombre_entidad(nombre)
        partes = clave.split()
        if len(partes) >= 2 and all(p in tokens_mensaje for p in partes):
            rechazadas.add(clave)

    if rechazadas:
        logger.info(
            "[ValidatorAgent] El turista ha rechazado %d parada(s); no se repondrán.",
            len(rechazadas),
        )
    return rechazadas


def _corregir_tipos(dias: dict[str, list[dict]], candidatos: list[dict]) -> int:
    """
    Corrige el campo 'tipo' de cada parada usando el catálogo recuperado.

    El planificador etiqueta mal con frecuencia: coloca restaurantes como
    'lugar' (se ha visto "La Cruz Chica" listada como monumento), lo que además
    burla las reglas de composición, porque el contador de comidas no lo ve.
    Como el tipo real está en los metadatos de ChromaDB, se impone desde ahí.

    Parámetros
    ----------
    dias       : dict[str, list[dict]]  Itinerario por días.
    candidatos : list[dict]             Entidades recuperadas {nombre, tipo}.

    Retorna
    -------
    int  Número de tipos corregidos.
    """
    tipos_reales = {
        normalizar_nombre_entidad(c.get("nombre", "")): c.get("tipo")
        for c in candidatos
        if c.get("nombre") and c.get("tipo")
    }
    if not tipos_reales:
        return 0

    corregidos = 0
    for actividades in dias.values():
        for actividad in actividades:
            clave = normalizar_nombre_entidad(actividad.get("nombre", ""))
            real  = tipos_reales.get(clave)
            if real and real != actividad.get("tipo"):
                logger.info(
                    "[ValidatorAgent] '%s' estaba como '%s' y es '%s'.",
                    actividad.get("nombre"), actividad.get("tipo"), real,
                )
                actividad["tipo"] = real
                corregidos += 1

    return corregidos


def _rellenar_descripciones(dias: dict[str, list[dict]], candidatos: list[dict]) -> int:
    """
    Pone a cada parada la descripción del chunk del que salió.

    Al planificador ya no se le pide que escriba descripciones: hacerlo
    disparaba la longitud de la respuesta (más de 9.000 caracteres para un fin
    de semana), agotaba los max_tokens y devolvía un JSON cortado por la mitad.
    Aquí se rellenan desde el texto recuperado, que además es la fuente
    original y no una paráfrasis del modelo.

    Parámetros
    ----------
    dias       : dict[str, list[dict]]  Itinerario por días.
    candidatos : list[dict]             Entidades recuperadas {nombre, texto}.

    Retorna
    -------
    int  Número de descripciones rellenadas.
    """
    textos = {
        normalizar_nombre_entidad(c.get("nombre", "")): c.get("texto", "")
        for c in candidatos
        if c.get("nombre")
    }

    rellenadas = 0
    for actividades in dias.values():
        for actividad in actividades:
            if (actividad.get("descripcion") or "").strip():
                continue
            texto = textos.get(normalizar_nombre_entidad(actividad.get("nombre", "")))
            if texto:
                actividad["descripcion"] = _resumir(texto)
                rellenadas += 1

    return rellenadas


def _unificar_hotel(
    dias: dict[str, list[dict]],
    candidatos: list[dict],
    obligatorio: bool,
    excluir_ultimo: bool = False,
    excluidas: set[str] | None = None,
) -> tuple[int, bool]:
    """
    Hace que todas las noches se duerma en el MISMO alojamiento.

    El planificador proponía un hotel distinto cada día, que es justo lo que un
    turista no quiere: significaría cambiar de maleta a diario. Se elige un
    único alojamiento —el primero que ya apareciera en el plan, o el primer
    candidato recuperado si el modelo lo omitió— y se repite en todos los días.

    Parámetros
    ----------
    dias        : dict[str, list[dict]]  Itinerario ya compuesto.
    candidatos  : list[dict]             Entidades recuperadas.
    obligatorio : bool                   Si el turista pidió alojamiento y hay
                                         que añadirlo aunque el modelo no lo
                                         pusiera.
    excluir_ultimo : bool                Deja el último día sin alojamiento.
                                         Se usa cuando el turista ha dicho que
                                         se marcha ese día: esa noche ya no
                                         duerme en la ciudad.

    Retorna
    -------
    tuple[int, bool]  Noches homogeneizadas y si se añadió alguna desde cero.
    """
    # Alojamiento de referencia: el primero que ya estuviera en el plan.
    referencia: dict | None = None
    for actividades in dias.values():
        for actividad in actividades:
            if actividad.get("tipo") == "hotel":
                referencia = actividad
                break
        if referencia:
            break

    anadido = False
    if referencia is None:
        if not obligatorio:
            return 0, False
        hoteles = [
            c for c in candidatos
            if c.get("tipo") == "hotel"
            and normalizar_nombre_entidad(c.get("nombre", "")) not in (excluidas or set())
        ]
        if not hoteles:
            logger.info("[ValidatorAgent] Se pidió alojamiento pero no hay hoteles.")
            return 0, False
        referencia = {
            "hora":        _a_texto(_HORA_HOTEL, _DURACION_POR_TIPO["hotel"]),
            "tipo":        "hotel",
            "nombre":      hoteles[0].get("nombre", ""),
            "descripcion": _resumir(hoteles[0].get("texto", "")),
            "distancia_desde_anterior_km": 0.0,
            "advertencia":     False,
            "mensaje_horario": "",
        }
        anadido = True

    noches = 0
    ultimo = list(dias.keys())[-1] if dias else None

    for dia, actividades in dias.items():
        sin_hotel = [a for a in actividades if a.get("tipo") != "hotel"]

        if excluir_ultimo and dia == ultimo:
            dias[dia] = sin_hotel
            continue

        # La misma ficha en todos los días, pero copias independientes: cada
        # noche lleva su propia distancia desde la parada anterior.
        noche = dict(referencia)
        noche["hora"] = _a_texto(_HORA_HOTEL, _DURACION_POR_TIPO["hotel"])
        dias[dia] = sin_hotel + [noche]
        noches += 1

    return noches, anadido


def _eliminar_repetidos(dias: dict[str, list[dict]]) -> tuple[dict[str, list[dict]], int]:
    """
    Elimina entidades repetidas en el conjunto del itinerario.

    La comparación usa la misma normalización que el motor de búsqueda, así
    que "Basílica de San Ildefonso" y "Admirar la Basílica de San Ildefonso"
    cuentan como la misma parada. Se conserva siempre la primera aparición.

    Parámetros
    ----------
    dias : dict[str, list[dict]]  Itinerario por días.

    Retorna
    -------
    tuple[dict[str, list[dict]], int]  Itinerario limpio y número de descartes.
    """
    vistos: set[str] = set()
    limpio: dict[str, list[dict]] = {}
    descartados = 0

    for dia, actividades in dias.items():
        conservadas: list[dict] = []
        for actividad in actividades:
            clave = normalizar_nombre_entidad(actividad.get("nombre", ""))
            # El hotel puede repetirse: se duerme varias noches en el mismo sitio.
            if actividad.get("tipo") != "hotel" and clave in vistos:
                descartados += 1
                continue
            vistos.add(clave)
            conservadas.append(actividad)
        limpio[dia] = conservadas

    return limpio, descartados


def _recalcular_distancias(dias: dict[str, list[dict]]) -> int:
    """
    Recalcula 'distancia_desde_anterior_km' sobre el orden ya definitivo.

    Tiene que hacerse aquí y no en el planificador: al reordenar las paradas,
    eliminar comidas sobrantes y mover el hotel al final del día, las
    distancias que había calculado el planificador dejan de corresponder con
    la ruta real.

    Parámetros
    ----------
    dias : dict[str, list[dict]]  Itinerario ya corregido.

    Retorna
    -------
    int  Número de tramos con distancia real (> 0 km).
    """
    mapa = construir_mapa_coordenadas()
    if not mapa:
        logger.warning("[ValidatorAgent] Sin mapa de coordenadas: distancias a 0.")
        return 0

    tramos = 0

    for actividades in dias.values():
        coords_anterior: tuple[float, float] | None = None

        for actividad in actividades:
            coords = buscar_coordenadas(actividad.get("nombre", ""), mapa)

            if coords_anterior is None or coords is None:
                actividad["distancia_desde_anterior_km"] = 0.0
            else:
                distancia = calcular_distancia_haversine(
                    coords_anterior[0], coords_anterior[1],
                    coords[0],          coords[1],
                )
                actividad["distancia_desde_anterior_km"] = round(distancia, 3)
                if distancia > 0:
                    tramos += 1

            if coords is not None:
                coords_anterior = coords

    return tramos


# ---------------------------------------------------------------------------
# Comprobación de horarios de apertura
# ---------------------------------------------------------------------------

def _anotar_horarios(
    dias: dict[str, list[dict]],
    contexto: list[str],
) -> int:
    """
    Rellena 'advertencia' y 'mensaje_horario' comprobando la apertura real.

    Busca en los chunks recuperados el texto que menciona la entidad y le pasa
    su horario a 'verificar_apertura'. El formateador de itinerarios ya sabe
    pintar ambos campos.

    Parámetros
    ----------
    dias     : dict[str, list[dict]]  Itinerario por días.
    contexto : list[str]              Chunks recuperados por el planificador.

    Retorna
    -------
    int  Número de actividades marcadas con advertencia.
    """
    marcadas = 0

    # Se normaliza el contexto una sola vez: es la parte cara del bucle.
    contexto_normalizado = [
        (chunk, normalizar_nombre_entidad(chunk)) for chunk in contexto
    ]

    for dia, actividades in dias.items():
        for actividad in actividades:
            if actividad.get("tipo") == "hotel":
                continue

            clave = normalizar_nombre_entidad(actividad.get("nombre", ""))
            if not clave:
                continue

            # Chunk que menciona la entidad Y contiene información de horario.
            # Exigir lo segundo es lo que hace útil el aviso: si se aceptara
            # cualquier chunk, 'verificar_apertura' devolvería "horario no
            # disponible" para casi todas las paradas y la advertencia dejaría
            # de significar nada (se marcaban 5 de cada 7 actividades).
            texto_horario = ""
            for chunk, chunk_norm in contexto_normalizado:
                if clave in chunk_norm and _tiene_datos_horario(chunk):
                    texto_horario = chunk
                    break

            if not texto_horario:
                continue

            try:
                resultado = verificar_apertura(
                    dia_semana     = dia,
                    hora_propuesta = _hora_inicio(actividad),
                    texto_horario  = texto_horario,
                )
            except Exception as exc:   # nunca debe tumbar el grafo
                logger.warning(
                    "[ValidatorAgent] Error comprobando horario de '%s': %s",
                    actividad.get("nombre"), exc,
                )
                continue

            if not resultado["disponible"] or resultado["advertencia"]:
                actividad["advertencia"]     = True
                actividad["mensaje_horario"] = resultado["mensaje"]
                marcadas += 1

    return marcadas


# ---------------------------------------------------------------------------
# Nodo del grafo
# ---------------------------------------------------------------------------

def agente_validador(state):
    """
    Nodo LangGraph: valida y repara el itinerario generado por el planificador.

    Parámetros
    ----------
    state : AgentState
        Se leen 'itinerario_actual' y 'contexto_recuperado'.

    Retorna
    -------
    dict
        {'itinerario_actual': ...} con el plan corregido, o {} si no había
        nada que validar (LangGraph interpreta {} como "sin cambios").
    """
    itinerario = state.get("itinerario_actual") or {}
    dias = itinerario.get("dias") or {}

    if not dias:
        logger.info("[ValidatorAgent] No hay itinerario que validar.")
        return {}

    logger.info("[ValidatorAgent] Validando itinerario de %d día(s)...", len(dias))

    correcciones_totales: list[str] = []
    candidatos = state.get("candidatos_itinerario") or []

    # -- 1. Corregir el tipo de cada parada --------------------------------
    # Lo primero de todo: si un restaurante viene etiquetado como 'lugar', el
    # contador de comidas no lo ve y las reglas de composición se aplican sobre
    # datos falsos.
    tipos_corregidos = _corregir_tipos(dias, candidatos)
    if tipos_corregidos:
        correcciones_totales.append(f"{tipos_corregidos} tipo(s) de parada corregidos")

    # -- 2. Entidades repetidas en todo el plan ----------------------------
    # Se hace ANTES de componer: si se quitaran paradas después, un día podría
    # quedarse con más comidas que visitas y romper la invariante ya aplicada.
    dias_sin_repes, descartados = _eliminar_repetidos(dias)
    if descartados:
        correcciones_totales.append(f"{descartados} parada(s) repetida(s) eliminada(s)")

    # -- 3. Completar los días escasos y aplicar las reglas de composición --

    # Entidades ya colocadas: evita que el relleno repita nada entre días.
    usados: set[str] = {
        normalizar_nombre_entidad(actividad.get("nombre", ""))
        for actividades in dias_sin_repes.values()
        for actividad in actividades
    }

    # Ventana real del viaje: el turista suele decir cuándo llega y cuándo se
    # va, y el planificador lo ignora (montaba el primer día desde las 09:00
    # aunque llegara por la tarde).
    llegada, salida = _detectar_llegada_y_salida(state.get("messages") or [])
    if llegada is not None or salida is not None:
        logger.info(
            "[ValidatorAgent] Ventana del viaje: llegada=%s, salida=%s.",
            _a_texto(llegada, 0)[:5] if llegada is not None else "sin indicar",
            _a_texto(salida, 0)[:5] if salida is not None else "sin indicar",
        )

    # Paradas que el turista acaba de rechazar por su nombre: el relleno no
    # debe reponerlas, o pedir "cámbiame el Mercado" no serviría de nada.
    rechazadas = _entidades_rechazadas(state.get("messages") or [], candidatos)

    nombres_dias = list(dias_sin_repes.keys())
    dias_corregidos: dict[str, list[dict]] = {}
    anadidas_totales = 0

    for indice, (dia, actividades) in enumerate(dias_sin_repes.items()):
        es_primero = indice == 0
        es_ultimo  = indice == len(nombres_dias) - 1

        inicio_dia = llegada if (es_primero and llegada is not None) else _INICIO_JORNADA
        fin_dia    = salida  if (es_ultimo  and salida  is not None) else _FIN_DIA

        completadas, anadidas = _completar_dia(
            list(actividades), candidatos, usados, rechazadas
        )
        anadidas_totales += anadidas

        corregidas, correcciones = _reconstruir_dia(completadas, inicio_dia, fin_dia)
        dias_corregidos[dia] = corregidas
        correcciones_totales.extend(f"{dia}: {c}" for c in correcciones)

    if anadidas_totales:
        correcciones_totales.append(
            f"{anadidas_totales} parada(s) añadidas desde el contexto recuperado"
        )

    # -- 4. Un único alojamiento para todas las noches ---------------------
    # Si el turista se marcha el último día, esa noche ya no duerme en Jaén.
    noches, hotel_anadido = _unificar_hotel(
        dias_corregidos,
        candidatos,
        obligatorio=_pide_alojamiento(state.get("messages") or []),
        excluir_ultimo=salida is not None,
        excluidas=rechazadas,
    )
    if hotel_anadido:
        correcciones_totales.append("alojamiento añadido: se había pedido y faltaba")
    elif noches > 1:
        correcciones_totales.append(f"mismo alojamiento fijado para {noches} noches")

    # -- 5. Descripciones desde el texto recuperado ------------------------
    descripciones = _rellenar_descripciones(dias_corregidos, candidatos)
    if descripciones:
        correcciones_totales.append(f"{descripciones} descripción(es) tomadas del contexto")

    # -- 6. Distancias sobre el orden definitivo ---------------------------
    tramos = _recalcular_distancias(dias_corregidos)
    logger.info("[ValidatorAgent] %d tramo(s) con distancia real calculada.", tramos)

    # -- 7. Horarios de apertura -------------------------------------------
    marcadas = _anotar_horarios(dias_corregidos, state.get("contexto_recuperado") or [])
    if marcadas:
        correcciones_totales.append(
            f"{marcadas} actividad(es) marcadas con advertencia de horario"
        )

    if correcciones_totales:
        logger.info(
            "[ValidatorAgent] %d corrección(es) aplicadas: %s",
            len(correcciones_totales), "; ".join(correcciones_totales),
        )
    else:
        logger.info("[ValidatorAgent] El itinerario ya cumplía todas las restricciones.")

    return {
        "itinerario_actual": {**itinerario, "dias": dias_corregidos},
    }
