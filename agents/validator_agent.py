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

import itertools
import logging
import re
import unicodedata

from langchain_core.messages import AIMessage, HumanMessage

from services.formateador_itinerario import (
    ID_MENSAJE_ITINERARIO,
    resumen_itinerario,
)
from services.geo_utils import (
    calcular_distancia_haversine,
    dentro_de_jaen,
    tramo_con_cuesta,
)
from services.edicion_itinerario import PALABRAS_RECHAZO
from services.limpieza_texto import limpiar_texto_chunk
from services.motor_busqueda_geo import (
    buscar_coordenadas,
    construir_mapa_coordenadas,
    construir_mapa_duraciones,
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

# Comidas de un día completo: almuerzo y cena. Las visitas NO tienen un número
# fijo: se calculan según lo que dure cada una (ver '_cupo_visitas').
_COMIDAS_POR_DIA = 2

# Tope de visitas por día. Cumple dos papeles a la vez y por eso es uno solo:
# es el máximo de paradas que se le ofrecen al turista en una jornada y el
# máximo que la reordenación por ruta puede permutar entera.
#
# El valor lo fija el CONFORT, no el coste de cálculo. Medido sobre un fin
# de semana con la recuperación real:
#
#    tope 4 → 4·4·4 visitas, 12 en total   (dias con huecos de horas)
#    tope 5 → 5·5·4 visitas, 14 en total
#    tope 6 → 6·6·5 visitas, 17 en total   (empieza a resultar agobiante)
#    tope 8 → identico al 6: quien limita ya es el catalogo, no el tope
#
# El coste de permutar tambien acota, aunque mas arriba: 720 ordenaciones
# con 6 visitas (0,01 s), 40.320 con 8 (0,47 s) y 362.880 con 9 (4,67 s).
# Con 5 el calculo es instantaneo y queda margen de sobra.
#
# Lo que este numero NO controla son las horas de visita: cinco paradas son
# hora y media si son plazas y ocho horas si son museos. Limitar por tiempo
# de visita en lugar de por numero de paradas queda pendiente.
_MAX_VISITAS_PERMUTABLES = 5

# Distancia por debajo de la cual dos paradas se consideran el mismo sitio.
#
# El valor sale de mirar la distribución real de distancias entre las 42
# entidades de tipo 'lugar' con coordenadas fiables. Los pares que quedarían
# fusionados según el umbral son: 10 a 0 m, 13 a 25 m, 17 a 50 m, 18 a 75 m,
# 22 a 100 m y 45 a 150 m. Hasta 100 m la cifra crece despacio y a partir de
# ahí se dispara, de modo que 50 m recoge el complejo del Palacio de
# Villardompardo entero —los Baños Árabes en el mismo punto, el Museo de Artes
# y Costumbres Populares a 16 m y el propio palacio a 30 m— sin llegar a
# fusionar la Plaza del Pósito con la Plaza Deán Mazas, que distan 85 m y son
# dos plazas distintas.
#
# Es una cura por código de un problema de los datos: lo limpio sería unificar
# esas entidades en el JSON y reindexar.
_METROS_MISMO_SITIO = 50.0

# Tipos a los que se aplica la deduplicación por posición.
#
# SOLO los lugares, y esto no es una restricción menor. El problema que se
# resuelve es que las guías scrapeadas titulan el mismo monumento de varias
# formas ("Baños Árabes", "Palacio de Villadompardo (Baños Árabes)"), y eso
# ocurre únicamente en el catálogo de lugares. Los restaurantes vienen de
# TripAdvisor con nombres únicos, y en el centro de Jaén están literalmente
# pegados: La Espuela a 15 m de La Maestra, Restaurante Plaza Vieja a 18 m de
# Gastrobar Al Cielo, La Cruz Chica a 12 m de Los Barriles. Aplicarles el
# filtro dejaba sin comidas los últimos días del plan, porque cada restaurante
# colocado bloqueaba a todos sus vecinos: en un plan de tres días, el domingo
# se quedaba sin almuerzo ni cena teniendo cinco candidatos libres.
_TIPOS_CON_DEDUP_POSICION: frozenset[str] = frozenset({"lugar"})

# Minutos que se reservan a un espacio abierto cuando no hay duración en los
# datos. Una plaza o un mirador son sitios de paso: darles la hora y media de
# un monumento dejaba el día lleno de huecos muertos.
_MINUTOS_ESPACIO_ABIERTO = 20

# Palabras que identifican un espacio abierto por el nombre de la parada.
_PALABRAS_ESPACIO_ABIERTO: frozenset[str] = frozenset({
    "plaza", "plazuela", "parque", "jardin", "jardines", "mirador",
    "arco", "puerta", "fuente", "alameda", "bulevar", "paseo",
})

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

# Días de la semana sin acentos, para localizar la franja que los acompaña.
_DIAS_DE_LA_SEMANA: tuple[str, ...] = (
    "lunes", "martes", "miercoles", "jueves", "viernes", "sabado", "domingo",
)

# Marcas de que una hora del reloj de 12 va por la tarde o por la noche. Se
# buscan justo DETRÁS del número ("a las 8 de la tarde"), no en toda la frase:
# en "llego por la tarde a las 9 de la mañana" mandaría la que acompaña al
# número, que es la que el turista está precisando.
_PATRON_MERIDIANO_TARDE = re.compile(
    r"^\s*(?:de|por)\s+la\s+(?:tarde|noche)|^\s*(?:pm|p\.m\.)"
)

# Franjas del día en lenguaje corriente, en minutos desde medianoche.
# Se interpretan distinto según se hable de LLEGAR o de IRSE: "por la tarde"
# como llegada significa "a partir de las 16:00", y como salida "hasta las
# 18:00". El planificador ignora estas indicaciones y arranca siempre el plan
# a las 09:00, así que la corrección se hace aquí.
#
# Se admiten las dos preposiciones: el turista escribe indistintamente "llego
# por la tarde" y "llego de tarde", y con solo "por la" se perdía la mitad de
# los casos.
_FRANJAS_LLEGADA: tuple[tuple[str, int], ...] = (
    ("primera hora",     8 * 60),
    ("por la manana",    9 * 60),
    ("de la manana",     9 * 60),
    ("al mediodia",     13 * 60),
    ("a mediodia",      13 * 60),
    ("despues de comer",16 * 60),
    ("tras comer",      16 * 60),
    ("por la tarde",    16 * 60),
    ("de la tarde",     16 * 60),
    ("por la noche",    20 * 60),
    ("de la noche",     20 * 60),
)

_FRANJAS_SALIDA: tuple[tuple[str, int], ...] = (
    ("primera hora",     9 * 60),
    ("por la manana",   12 * 60),
    ("de la manana",    12 * 60),
    ("al mediodia",     14 * 60),
    ("a mediodia",      14 * 60),
    ("despues de comer",16 * 60),
    ("por la tarde",    18 * 60),
    ("de la tarde",     18 * 60),
    ("por la noche",    22 * 60),
    ("de la noche",     22 * 60),
)

# Horas escritas con letra. "Llego el viernes a las seis de la tarde" es tan
# corriente como "a las 6", y sin esto la llegada no se detectaba: el patrón
# de hora explícita solo miraba dígitos y el repliegue por franjas buscaba
# "por la tarde", de modo que el viernes volvía a empezar a las 09:00.
_HORAS_EN_LETRA: dict[str, int] = {
    "una": 1, "dos": 2, "tres": 3, "cuatro": 4, "cinco": 5, "seis": 6,
    "siete": 7, "ocho": 8, "nueve": 9, "diez": 10, "once": 11, "doce": 12,
}

# "a las 16:30", "a las seis", "a la una y media", "a las 8 y cuarto".
_PATRON_HORA_DICHA = re.compile(
    r"a la(?:s)?\s+(\d{1,2}|" + "|".join(_HORAS_EN_LETRA) + r")"
    r"(?::(\d{2})|\s+y\s+(media|cuarto))?"
)

_MINUTOS_EN_LETRA: dict[str, int] = {"media": 30, "cuarto": 15}

# Verbos con los que se introduce cada extremo del viaje.
_VERBOS_LLEGADA = ("llego", "llegamos", "llegada", "aterrizo", "aterrizamos", "entro")
_VERBOS_SALIDA  = ("me voy", "nos vamos", "salgo", "salimos", "vuelvo", "volvemos",
                   "regreso", "regresamos", "me marcho", "nos marchamos", "salida")

# Expresiones con las que el turista rechaza una parada concreta. Viven en
# 'services/edicion_itinerario.py' porque el router y el planificador miran la
# misma lista; tenerla por triplicado era pedir que se desincronizaran.
_PALABRAS_RECHAZO = PALABRAS_RECHAZO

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


def _bloques_visitas(
    hay_almuerzo: bool,
    hay_cena: bool,
    inicio_dia: int,
    fin_dia: int,
) -> list[tuple[int, int]]:
    """
    Devuelve los tramos del día en los que caben visitas.

    Son dos: la mañana hasta el almuerzo y la tarde entre el almuerzo y la
    cena. Se recortan a la ventana real del viaje, de modo que quien llega por
    la tarde no tiene bloque de mañana y quien se va pronto no tiene el de
    tarde. Los tramos que no dan ni para una visita se descartan.

    Vive aparte porque lo necesitan dos pasos distintos: el reparto horario,
    que coloca las visitas, y la reordenación por ruta, que necesita saber
    cuántas caben antes del almuerzo para repartirlas entre los dos tramos.

    Parámetros
    ----------
    hay_almuerzo : bool  Si el día tiene almuerzo programado.
    hay_cena     : bool  Si el día tiene cena programada.
    inicio_dia   : int   Minuto a partir del cual se puede programar.
    fin_dia      : int   Minuto hasta el que se puede programar.

    Retorna
    -------
    list[tuple[int, int]]  Tramos (inicio, fin) en minutos.
    """
    # El tramo se conserva si da para la visita MÁS CORTA posible. Antes se
    # exigía que cupiera hora y media, así que un hueco de 40 minutos se
    # descartaba entero aunque pudieran encajar dos plazas de veinte.
    fin_manana   = _FRANJA_ALMUERZO[0] if hay_almuerzo else _FRANJA_CENA[0]
    tope_visitas = min(fin_dia, _FIN_JORNADA)

    bloques: list[tuple[int, int]] = [
        (max(inicio_dia, _INICIO_JORNADA), min(fin_manana, tope_visitas)),
    ]

    if hay_almuerzo:
        inicio_tarde = (
            _FRANJA_ALMUERZO[0] + _DURACION_POR_TIPO["restaurante"] + _MINUTOS_TRASLADO
        )
        fin_tarde = _FRANJA_CENA[0] if hay_cena else _FIN_JORNADA
        bloques.append((max(inicio_tarde, inicio_dia), min(fin_tarde, tope_visitas)))

    return [(i, f) for i, f in bloques if f - i >= _MINUTOS_ESPACIO_ABIERTO]


def _duracion_visita(nombre: str, duraciones: dict[str, int] | None) -> int:
    """
    Minutos que se reservan para una visita concreta.

    Prioridad: el dato real indexado y, si no lo hay, un valor por defecto
    según lo que sea el sitio.

    De las 79 entidades de tipo 'lugar' solo 35 traen la duración en la base.
    Aplicar a todas las demás la hora y media de antes trataba igual a la
    Plaza Deán Mazas que al Castillo de Santa Catalina. Los espacios abiertos
    —plazas, parques, miradores, arcos, puertas y fuentes— son sitios de paso
    y se les reservan veinte minutos; el resto conserva la hora y media, que
    es una aproximación razonable (la mediana de las duraciones conocidas es
    de una hora).

    Es una heurística por el NOMBRE, y como tal puede fallar en algún caso;
    el arreglo de fondo sería completar la duración en los datos.

    Parámetros
    ----------
    nombre     : str          Nombre de la parada.
    duraciones : dict | None  Mapa {clave canónica → minutos}.

    Retorna
    -------
    int  Minutos de la visita.
    """
    if duraciones:
        minutos = duraciones.get(normalizar_nombre_entidad(nombre))
        if minutos:
            return minutos

    palabras = set(re.findall(r"\w+", _sin_acentos(nombre)))
    if palabras & _PALABRAS_ESPACIO_ABIERTO:
        return _MINUTOS_ESPACIO_ABIERTO

    return _DURACION_POR_TIPO["lugar"]


def _admite_comidas(inicio_dia: int, fin_dia: int) -> tuple[bool, bool]:
    """
    Indica si la ventana del día da para almuerzo y para cena.

    Quien llega después de comer no almuerza ese día, y quien se va por la
    tarde no cena. Vive aparte porque lo necesitan dos pasos: la composición
    del día y el cálculo del cupo de visitas, que tiene que saber cuánto
    espacio dejan las comidas antes de decidir cuántas paradas caben.

    Retorna
    -------
    tuple[bool, bool]  (admite almuerzo, admite cena).
    """
    return (
        inicio_dia <= _FRANJA_ALMUERZO[0] and fin_dia >= _FRANJA_ALMUERZO[1],
        inicio_dia <= _FRANJA_CENA[0]     and fin_dia >= _FRANJA_CENA[0],
    )


def _cupo_visitas(
    actividades: list[dict],
    candidatos: list[dict],
    duraciones: dict[str, int] | None,
    inicio_dia: int,
    fin_dia: int,
) -> int:
    """
    Cuántas visitas caben en el día, según lo que dure cada una.

    Sustituye al tope fijo de cuatro visitas por día. Ese número se eligió
    cuando toda visita ocupaba hora y media: cuatro por hora y media más los
    traslados llenaban la jornada justa. Al pasar a duraciones reales dejó de
    tener sentido en las dos direcciones. Medido sobre la ventana de visitas
    disponible, con cuatro paradas fijas:

        4 visitas cortas (plazas e iglesias de 20-30 min) → 65 % del día vacío
        4 visitas medias (60-90 min)                      → 44 % vacío
        4 visitas largas (museos, castillo)               → 19 % vacío

    Ahora se van sumando duraciones reales, con su traslado, hasta llenar los
    tramos disponibles. Un día de plazas admite ocho paradas; uno de museos,
    tres. El tope absoluto está atado a '_MAX_VISITAS_PERMUTABLES' para que la
    reordenación por ruta siga probando todas las ordenaciones y devolviendo el
    óptimo: con nueve visitas serían 362.880 permutaciones y casi cinco
    segundos por día, contra medio segundo con ocho.

    Parámetros
    ----------
    actividades : list[dict]  Actividades que ya tiene el día.
    candidatos  : list[dict]  Entidades disponibles para rellenar.
    duraciones  : dict | None Duraciones reales indexadas.
    inicio_dia  : int         Minuto en que arranca la jornada.
    fin_dia      : int        Minuto en que termina.

    Retorna
    -------
    int  Número objetivo de visitas para ese día.
    """
    hay_almuerzo, hay_cena = _admite_comidas(inicio_dia, fin_dia)
    bloques = _bloques_visitas(hay_almuerzo, hay_cena, inicio_dia, fin_dia)
    disponible = sum(fin - inicio for inicio, fin in bloques)

    if disponible <= 0:
        return 0

    # Las visitas que el día ya trae ocupan su tiempo, quepan o no las demás.
    en_cola = [
        _duracion_visita(a.get("nombre", ""), duraciones)
        for a in actividades if a.get("tipo") == "lugar"
    ]
    en_cola += [
        _duracion_visita(c.get("nombre", ""), duraciones)
        for c in candidatos if c.get("tipo") == "lugar"
    ]

    caben = 0
    ocupado = 0
    for minutos in en_cola:
        if caben >= _MAX_VISITAS_PERMUTABLES:
            break
        siguiente = ocupado + minutos + (_MINUTOS_TRASLADO if caben else 0)
        if siguiente > disponible:
            break
        ocupado = siguiente
        caben += 1

    return caben


def _capacidad_bloque(duraciones: list[int], inicio: int, fin: int) -> int:
    """
    Cuántas visitas de la lista caben en un tramo, EN ESE ORDEN.

    Con duraciones reales el número ya no es fijo: en la misma mañana caben
    cuatro plazas de veinte minutos o una sola visita al Castillo. Por eso el
    corte entre mañana y tarde depende de qué visitas sean y en qué orden
    vayan, y hay que recalcularlo para cada ordenación que se evalúa.

    Parámetros
    ----------
    duraciones : list[int]  Minutos de cada visita, en el orden previsto.
    inicio     : int        Minuto en que empieza el tramo.
    fin        : int        Minuto en que termina el tramo.

    Retorna
    -------
    int  Cuántas de las primeras visitas caben.
    """
    caben = 0
    instante = inicio
    for minutos in duraciones:
        if instante + minutos > fin:
            break
        caben += 1
        instante += minutos + _MINUTOS_TRASLADO
    return caben


def _coordenadas_fiables(
    nombre: str,
    mapa: dict[str, tuple[float, float]],
) -> tuple[float, float] | None:
    """
    Devuelve las coordenadas de una entidad solo si son creíbles.

    Es 'buscar_coordenadas' con una comprobación añadida: que el punto caiga
    dentro del marco geográfico de Jaén. La geocodificación automática dejó
    doce entidades mal situadas, y la Plaza de la Constitución —una plaza del
    centro— figura a más de treinta kilómetros. Sin este filtro, que el
    planificador incluyera una de ellas metía en el itinerario un tramo de 35
    km entre dos paradas que están a cinco minutos andando.

    Cuando las coordenadas no son fiables se devuelve None, que es como se
    tratan las entidades que directamente no las tienen: no se inventa una
    distancia.

    Parámetros
    ----------
    nombre : str   Nombre de la entidad tal como aparece en el itinerario.
    mapa   : dict  Mapa devuelto por 'construir_mapa_coordenadas'.

    Retorna
    -------
    tuple[float, float] | None  Coordenadas fiables, o None.
    """
    coords = buscar_coordenadas(nombre, mapa)
    if coords is None or not dentro_de_jaen(coords[0], coords[1]):
        return None
    return coords


def _longitud_ruta(
    puntos: list[tuple[float, float] | None],
) -> float:
    """
    Suma las distancias entre puntos consecutivos, saltándose los huecos.

    Las paradas sin coordenadas fiables no rompen la cadena: se ignoran y el
    tramo se mide entre las dos que sí las tienen. De lo contrario, un solo
    monumento sin geolocalizar dejaría el resto del día sin ordenar.

    Parámetros
    ----------
    puntos : list[tuple[float, float] | None]  Coordenadas en orden de visita.

    Retorna
    -------
    float  Kilómetros totales del recorrido.
    """
    total = 0.0
    anterior: tuple[float, float] | None = None

    for punto in puntos:
        if punto is None:
            continue
        if anterior is not None:
            total += calcular_distancia_haversine(
                anterior[0], anterior[1], punto[0], punto[1]
            )
        anterior = punto

    return total


def _ordenar_visitas_por_ruta(
    visitas: list[dict],
    anclas: list[tuple[float, float] | None],
    bloque_manana: tuple[int, int] | None,
    mapa: dict[str, tuple[float, float]],
    duraciones: dict[str, int] | None = None,
) -> list[dict]:
    """
    Reordena las visitas de un día para minimizar el recorrido a pie.

    Es la 'navegación indexada' del diseño: cada parada se elige en función de
    dónde queda la anterior, en lugar de respetar el orden en que las escribió
    el planificador, que no tiene ninguna noción del plano de la ciudad.

    La reordenación NO es libre. Las comidas van a franja española fija y el
    alojamiento cierra el día, así que actúan de anclajes: el recorrido que se
    evalúa es

        origen → visitas de mañana → almuerzo → visitas de tarde → cena → hotel

    y solo se permutan las visitas entre esos puntos fijos. El alojamiento
    entra en la cuenta aunque no se pueda mover: dejarlo fuera hacía que se
    optimizara un recorrido distinto del que después se mide, y algún día
    acababa siendo más largo que antes de reordenarlo.

    Con seis visitas o menos se prueban TODAS las ordenaciones posibles (720
    como mucho, cuestión de milisegundos), de modo que el resultado es el
    óptimo y no una aproximación voraz. Por encima de ese número se conserva
    el orden recibido: un día con siete visitas ya se recorta antes por falta
    de hueco, así que el caso no llega a darse en la práctica.

    Parámetros
    ----------
    visitas       : list[dict]  Actividades de tipo 'lugar' del día.
    anclas        : list        Coordenadas de [origen, almuerzo, cena,
                                alojamiento], con None donde no haya ancla.
    bloque_manana : tuple | None (inicio, fin) del tramo de mañana. El corte
                                entre mañana y tarde se calcula DENTRO de cada
                                permutación, porque con duraciones reales
                                depende de qué visitas vayan primero.
    mapa          : dict        Mapa de coordenadas.
    duraciones    : dict | None Duraciones reales indexadas.

    Retorna
    -------
    list[dict]  Las mismas visitas, en el orden que acorta el recorrido.
    """
    if len(visitas) < 2 or len(visitas) > _MAX_VISITAS_PERMUTABLES or not mapa:
        return visitas

    coords = [_coordenadas_fiables(v.get("nombre", ""), mapa) for v in visitas]

    # Sin al menos dos paradas ubicables no hay nada que optimizar.
    if sum(1 for c in coords if c is not None) < 2:
        return visitas

    origen, almuerzo, cena, hotel = (list(anclas) + [None] * 4)[:4]
    minutos = [_duracion_visita(v.get("nombre", ""), duraciones) for v in visitas]

    def recorrido(orden: tuple[int, ...]) -> float:
        corte = (
            _capacidad_bloque([minutos[i] for i in orden], *bloque_manana)
            if bloque_manana else 0
        )
        puntos: list[tuple[float, float] | None] = [origen]
        puntos += [coords[i] for i in orden[:corte]]
        puntos.append(almuerzo)
        puntos += [coords[i] for i in orden[corte:]]
        puntos.append(cena)
        puntos.append(hotel)
        return _longitud_ruta(puntos)

    indices = tuple(range(len(visitas)))
    mejor = min(itertools.permutations(indices), key=recorrido)

    if mejor == indices:
        return visitas

    return [visitas[i] for i in mejor]


def _repartir_visitas(
    visitas: list[dict],
    hay_almuerzo: bool,
    hay_cena: bool,
    inicio_dia: int = _INICIO_JORNADA,
    fin_dia: int = _FIN_DIA,
    duraciones: dict[str, int] | None = None,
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
    duraciones   : dict | None Mapa {clave canónica → minutos} de las
                               duraciones reales indexadas.

    Retorna
    -------
    tuple[list[dict], int]  Visitas recolocadas y número de descartes.
    """
    bloques = _bloques_visitas(hay_almuerzo, hay_cena, inicio_dia, fin_dia)

    colocadas: list[dict] = []
    pendientes = list(visitas)

    for inicio_bloque, fin_bloque in bloques:
        instante = inicio_bloque
        while pendientes:
            # Cada parada dura lo suyo: media hora en San Bartolomé, dos en el
            # Castillo. Antes se reservaba hora y media para todas, así que una
            # visita de treinta minutos dejaba una hora muerta detrás.
            minutos = _duracion_visita(pendientes[0].get("nombre", ""), duraciones)
            if instante + minutos > fin_bloque:
                break

            visita = dict(pendientes.pop(0))
            visita["hora"] = _a_texto(instante, minutos)
            colocadas.append(visita)
            instante += minutos + _MINUTOS_TRASLADO

    return colocadas, len(pendientes)


def _completar_dia(
    actividades: list[dict],
    candidatos: list[dict],
    usados: set[str],
    excluidas: set[str] | None = None,
    mapa: dict[str, tuple[float, float]] | None = None,
    ocupados: dict[str, list[tuple[float, float]]] | None = None,
    cupo_visitas: int = _MAX_VISITAS_PERMUTABLES,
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
    mapa        : dict | None Mapa de coordenadas, para no reponer un sitio que
                              ya está en el plan bajo otro nombre.
    ocupados    : dict | None {tipo: [coordenadas]} ya presentes en el plan.
                              Se actualiza in situ, igual que 'usados'.
    cupo_visitas: int         Visitas objetivo del día, calculado a partir de
                              lo que dura cada una (ver '_cupo_visitas').

    Retorna
    -------
    tuple[list[dict], int]  Actividades del día y número de altas añadidas.
    """
    visitas = sum(1 for a in actividades if a.get("tipo") == "lugar")
    comidas = sum(1 for a in actividades if a.get("tipo") == "restaurante")

    faltan = {
        "lugar":       max(0, cupo_visitas - visitas),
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

            nombre_candidato = candidato.get("nombre", "")
            clave = normalizar_nombre_entidad(nombre_candidato)
            if not clave or clave in usados or clave in (excluidas or set()):
                continue

            # Rellenar con un sitio que ya está en el plan bajo otro nombre
            # sería peor que dejar el hueco: el turista vería dos paradas de
            # hora y media separadas por cero metros.
            coords = (
                _coordenadas_fiables(nombre_candidato, mapa)
                if mapa and tipo in _TIPOS_CON_DEDUP_POSICION else None
            )
            del_tipo = ocupados.setdefault(tipo, []) if ocupados is not None else []
            if _demasiado_cerca(coords, del_tipo):
                continue

            usados.add(clave)
            if coords is not None:
                del_tipo.append(coords)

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
    mapa: dict[str, tuple[float, float]] | None = None,
    origen: tuple[float, float] | None = None,
    duraciones: dict[str, int] | None = None,
) -> tuple[list[dict], list[str]]:
    """
    Aplica todas las reglas de composición a las actividades de un día.

    Parámetros
    ----------
    actividades : list[dict]  Actividades tal como las generó el LLM.
    inicio_dia  : int         Minuto a partir del cual empieza la jornada.
                              Distinto de 09:00 cuando el turista llega tarde.
    fin_dia     : int         Minuto en el que termina la jornada.
    mapa        : dict | None Mapa de coordenadas. Si se indica, las visitas se
                              reordenan para acortar el recorrido a pie.
    origen      : tuple | None
                  Punto desde el que arranca el día: la ubicación del turista
                  el primer día, y el alojamiento de la noche anterior en los
                  siguientes.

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
    admite_almuerzo, admite_cena = _admite_comidas(inicio_dia, fin_dia)

    comidas_ok = _seleccionar_comidas(comidas, admite_almuerzo, admite_cena)
    if len(comidas) > len(comidas_ok):
        correcciones.append(f"{len(comidas)} comidas reducidas a {len(comidas_ok)}")

    hay_almuerzo = any(_a_minutos(c["hora"]) == _FRANJA_ALMUERZO[0] for c in comidas_ok)
    hay_cena     = any(_a_minutos(c["hora"]) == _FRANJA_CENA[0]     for c in comidas_ok)

    # -- Navegación indexada: cada visita se elige por dónde queda la anterior
    # Va ANTES del reparto horario porque este consume la lista en orden: las
    # primeras llenan la mañana y el resto la tarde, así que reordenar aquí
    # decide a la vez el orden y en qué bloque cae cada parada.
    if mapa:
        almuerzo = next(
            (c for c in comidas_ok if _a_minutos(c["hora"]) == _FRANJA_ALMUERZO[0]),
            None,
        )
        cena = next(
            (c for c in comidas_ok if _a_minutos(c["hora"]) == _FRANJA_CENA[0]),
            None,
        )
        anclas = [
            origen,
            _coordenadas_fiables(almuerzo.get("nombre", ""), mapa) if almuerzo else None,
            _coordenadas_fiables(cena.get("nombre", ""), mapa) if cena else None,
            # El alojamiento cierra el día: no se mueve, pero su tramo cuenta.
            _coordenadas_fiables(hoteles[0].get("nombre", ""), mapa) if hoteles else None,
        ]
        bloques_dia = _bloques_visitas(hay_almuerzo, hay_cena, inicio_dia, fin_dia)
        visitas_ordenadas = _ordenar_visitas_por_ruta(
            visitas, anclas,
            bloques_dia[0] if bloques_dia else None,
            mapa, duraciones,
        )
        if visitas_ordenadas is not visitas:
            correcciones.append("visitas reordenadas para acortar el recorrido")
        visitas = visitas_ordenadas

    # -- Regla 5: reprogramar las visitas para que no solapen ---------------
    visitas_ok, descartadas = _repartir_visitas(
        visitas, hay_almuerzo, hay_cena, inicio_dia, fin_dia, duraciones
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

    La ventana se busca en TODA la conversación, del mensaje más reciente
    hacia atrás, y cada extremo se queda con la primera mención que encuentra.
    Mirar solo el último mensaje bastaba mientras el plan se generaba de una
    vez, pero con la edición dejó de valer: al pedir "cambia el Palacio del
    Condestable Iranzo", ese mensaje no habla de horas, la ventana se perdía
    entera y el viernes volvía a empezar a las 09:00 aunque el turista hubiera
    dicho al principio que llegaba a las seis de la tarde. Con la jornada
    completa recuperada cabían además muchas más paradas, así que un plan de
    10 se convertía en uno de 16.

    Parámetros
    ----------
    messages : list  Historial del grafo.

    Retorna
    -------
    tuple[int | None, int | None]
        Minutos de inicio del primer día y de fin del último. None cuando el
        turista no lo ha indicado, en cuyo caso se usa la jornada completa.
    """
    llegada: int | None = None
    salida:  int | None = None

    for mensaje in reversed(messages or []):
        if not isinstance(mensaje, HumanMessage):
            continue

        texto = _sin_acentos(str(mensaje.content or ""))
        if not texto:
            continue

        esta_llegada, esta_salida = _ventana_de_texto(texto)

        # El mensaje más reciente que menciona cada extremo es el que manda:
        # así el turista puede corregirse a media conversación.
        if llegada is None:
            llegada = esta_llegada
        if salida is None:
            salida = esta_salida

        if llegada is not None and salida is not None:
            break

    return llegada, salida


def _ventana_de_texto(texto: str) -> tuple[int | None, int | None]:
    """
    Extrae la hora de llegada y la de salida de UN mensaje.

    Parámetros
    ----------
    texto : str  Mensaje del turista, ya en minúsculas y sin acentos.

    Retorna
    -------
    tuple[int | None, int | None]  Minutos de llegada y de salida.
    """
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
        explicita = _PATRON_HORA_DICHA.search(tramo)
        if explicita:
            dicha = explicita.group(1)
            horas = int(dicha) if dicha.isdigit() else _HORAS_EN_LETRA[dicha]
            minutos = int(
                explicita.group(2) or _MINUTOS_EN_LETRA.get(explicita.group(3) or "", 0)
            )

            # El reloj de 12 horas: "a las 8 de la tarde" son las 20:00, no
            # las 8. Sin esto, "llegamos a las 10 de la mañana y nos vamos a
            # las 8 de la tarde" daba una ventana de 10:00 a 08:00 —negativa—,
            # el día se quedaba sin ningún tramo donde colocar visitas y el
            # turista recibía un itinerario COMPLETAMENTE VACÍO.
            resto = tramo[explicita.end():]
            if horas < 12 and _PATRON_MERIDIANO_TARDE.search(resto):
                horas += 12

            if 0 <= horas < 24 and 0 <= minutos < 60:
                return horas * 60 + minutos
        for expresion, valor in franjas:
            if expresion in tramo:
                return valor
        return None

    llegada = _hora(_tramo(_VERBOS_LLEGADA), _FRANJAS_LLEGADA)
    salida  = _hora(_tramo(_VERBOS_SALIDA),  _FRANJAS_SALIDA)

    # Sin verbo tampoco hay que rendirse. "Organízame un itinerario para
    # viernes POR LA TARDE y sábado completo" acota el primer día igual de
    # claro que "llego el viernes por la tarde", pero no dice "llego", así que
    # la restricción se perdía entera y el plan arrancaba el viernes a las
    # 09:00. Se busca la franja pegada al primer día nombrado.
    if llegada is None:
        llegada = _franja_del_primer_dia(texto)

    return llegada, salida


def _franja_del_primer_dia(texto: str) -> int | None:
    """
    Busca una franja horaria pegada al primer día de la semana que se nombre.

    Solo se mira el PRIMER día nombrado, porque es el único que puede acotar
    el arranque del plan: lo que diga del último se interpreta como salida y
    de eso se ocupa el tramo de los verbos.

    Parámetros
    ----------
    texto : str  Mensaje del turista, en minúsculas y sin acentos.

    Retorna
    -------
    int | None  Minuto de inicio, o None si no hay día o no lleva franja.
    """
    posiciones = [
        (texto.find(dia), dia) for dia in _DIAS_DE_LA_SEMANA
        if texto.find(dia) != -1
    ]
    if not posiciones:
        return None

    inicio, dia = min(posiciones)
    # Solo lo que viene inmediatamente detrás del día: "viernes por la tarde".
    # Si se mirara toda la frase, el "sábado completo" de después podría
    # colarse como franja del viernes.
    resto = texto[inicio + len(dia):inicio + len(dia) + 24]

    for expresion, valor in _FRANJAS_LLEGADA:
        if expresion in resto:
            return valor
    return None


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


def _demasiado_cerca(
    coords: tuple[float, float] | None,
    ocupados: list[tuple[float, float]],
) -> bool:
    """
    Indica si un punto coincide con otro ya incluido en el itinerario.

    Es la deduplicación POR POSICIÓN, que hace falta porque la de por nombre no
    llega: "Catedral de la Asunción" y "Pasear por la Plaza de Santa María"
    son claves distintas y están indexadas en las MISMAS coordenadas, así que
    el plan mandaba a las dos como paradas separadas de hora y media cada una.

    No es un caso aislado. De las 42 entidades de tipo 'lugar' con coordenadas
    fiables hay cuatro grupos que ocupan un punto idéntico —San Ildefonso con
    tres nombres, el Camarín de Jesús con tres, los Baños Árabes con tres y la
    Catedral con dos—, más el Museo de Artes y Costumbres Populares a 16 m y
    el Palacio de Villardompardo a 30 m, que son el mismo edificio.

    La comparación se hace SOLO ENTRE PARADAS DEL MISMO TIPO. Sin esa
    condición se descartaban monumentos por estar pegados a un restaurante:
    el Bagá y la Basílica de San Ildefonso distan 37 metros, y el plan perdía
    la basílica por haber colocado antes el restaurante. Un bar junto a una
    iglesia no es la iglesia; el problema que se quiere resolver es que la
    misma entidad esté indexada con varios nombres, y eso ocurre dentro de un
    tipo, no entre tipos.

    Parámetros
    ----------
    coords   : tuple | None  Coordenadas de la parada candidata.
    ocupados : list          Coordenadas ya aceptadas DE ESE MISMO TIPO.

    Retorna
    -------
    bool  True si la parada repite un punto ya presente en el plan.
    """
    if coords is None:
        return False

    return any(
        calcular_distancia_haversine(coords[0], coords[1], lat, lon) * 1000
        <= _METROS_MISMO_SITIO
        for lat, lon in ocupados
    )


def _eliminar_repetidos(
    dias: dict[str, list[dict]],
    mapa: dict[str, tuple[float, float]] | None = None,
) -> tuple[dict[str, list[dict]], int]:
    """
    Elimina entidades repetidas en el conjunto del itinerario.

    Se descarta por dos motivos. Por NOMBRE, con la misma normalización que el
    motor de búsqueda, así que "Basílica de San Ildefonso" y "Admirar la
    Basílica de San Ildefonso" cuentan como la misma parada. Y por POSICIÓN,
    porque las fuentes scrapeadas indexaron varios sitios con nombres que no
    se parecen en nada y las mismas coordenadas exactas.

    Se conserva siempre la primera aparición.

    Parámetros
    ----------
    dias : dict[str, list[dict]]  Itinerario por días.
    mapa : dict | None            Mapa de coordenadas. Sin él solo se compara
                                  por nombre, como antes.

    Retorna
    -------
    tuple[dict[str, list[dict]], int]  Itinerario limpio y número de descartes.
    """
    vistos: set[str] = set()
    ocupados: dict[str, list[tuple[float, float]]] = {}
    limpio: dict[str, list[dict]] = {}
    descartados = 0

    for dia, actividades in dias.items():
        conservadas: list[dict] = []
        for actividad in actividades:
            nombre = actividad.get("nombre", "")
            tipo   = actividad.get("tipo", "")
            clave  = normalizar_nombre_entidad(nombre)

            # El hotel puede repetirse: se duerme varias noches en el mismo
            # sitio, y además está en el punto donde acaba cada jornada.
            if tipo == "hotel":
                vistos.add(clave)
                conservadas.append(actividad)
                continue

            aplica_posicion = tipo in _TIPOS_CON_DEDUP_POSICION
            coords = (
                _coordenadas_fiables(nombre, mapa)
                if mapa and aplica_posicion else None
            )
            del_tipo = ocupados.setdefault(tipo, [])

            if clave in vistos or _demasiado_cerca(coords, del_tipo):
                descartados += 1
                continue

            vistos.add(clave)
            if coords is not None:
                del_tipo.append(coords)
            conservadas.append(actividad)

        limpio[dia] = conservadas

    return limpio, descartados


def _recalcular_distancias(
    dias: dict[str, list[dict]],
    mapa: dict[str, tuple[float, float]] | None = None,
) -> int:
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
    if mapa is None:
        mapa = construir_mapa_coordenadas()
    if not mapa:
        logger.warning("[ValidatorAgent] Sin mapa de coordenadas: distancias a 0.")
        return 0

    tramos = 0

    for actividades in dias.values():
        coords_anterior: tuple[float, float] | None = None

        for actividad in actividades:
            # Coordenadas comprobadas: una entidad mal geocodificada metía en
            # el itinerario un tramo de decenas de kilómetros entre dos
            # paradas del centro.
            coords = _coordenadas_fiables(actividad.get("nombre", ""), mapa)

            if coords_anterior is None or coords is None:
                actividad["distancia_desde_anterior_km"] = 0.0
                actividad["tramo_con_cuesta"] = False
            else:
                distancia = calcular_distancia_haversine(
                    coords_anterior[0], coords_anterior[1],
                    coords[0],          coords[1],
                )
                actividad["distancia_desde_anterior_km"] = round(distancia, 3)

                # Los tramos que suben o bajan del cerro de Santa Catalina se
                # marcan aquí, que es donde se conocen las coordenadas. La
                # distancia en línea recta los describe fatal: 876 metros
                # entre la Catedral y el Castillo, con 200 de desnivel por
                # medio, no son once minutos andando.
                actividad["tramo_con_cuesta"] = tramo_con_cuesta(
                    coords_anterior[0], coords_anterior[1],
                    coords[0],          coords[1],
                )

                if distancia > 0:
                    tramos += 1

            if coords is not None:
                coords_anterior = coords

    return tramos


def _ultima_parada_ubicable(
    dias: dict[str, list[dict]],
    mapa: dict[str, tuple[float, float]],
) -> tuple[str, tuple[float, float]] | None:
    """
    Localiza la última parada del itinerario que tenga coordenadas fiables.

    Se recorre hacia atrás porque el cierre del día suele ser el alojamiento,
    y si ese no se puede situar interesa la anterior antes que rendirse.

    Parámetros
    ----------
    dias : dict[str, list[dict]]  Itinerario ya corregido.
    mapa : dict                   Mapa de coordenadas.

    Retorna
    -------
    tuple[str, tuple[float, float]] | None
        Nombre y coordenadas de la última parada ubicable, o None si el plan
        está vacío o ninguna parada tiene coordenadas utilizables.
    """
    if not mapa:
        return None

    for actividades in reversed(list(dias.values())):
        for actividad in reversed(actividades):
            nombre = actividad.get("nombre", "")
            coords = _coordenadas_fiables(nombre, mapa)
            if coords is not None:
                return nombre, coords

    return None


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

    # El mapa se construye UNA vez: recorre la colección entera y lo necesitan
    # la deduplicación por posición, la reordenación por ruta de cada día y el
    # cálculo final de distancias.
    mapa_coords = construir_mapa_coordenadas()
    duraciones_visita = construir_mapa_duraciones()

    # -- 2. Entidades repetidas en todo el plan ----------------------------
    # Se hace ANTES de componer: si se quitaran paradas después, un día podría
    # quedarse con más comidas que visitas y romper la invariante ya aplicada.
    dias_sin_repes, descartados = _eliminar_repetidos(dias, mapa_coords)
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

    # Salvaguarda: una ventana invertida no acota el día, lo anula. Si la
    # salida cae antes que la llegada es que la frase se ha interpretado mal,
    # y en ese caso vale infinitamente más un plan de día completo que el
    # itinerario vacío que salía antes. Se descarta la ventana entera, porque
    # no hay forma de saber cuál de los dos extremos es el equivocado.
    if llegada is not None and salida is not None and salida <= llegada:
        logger.warning(
            "[ValidatorAgent] Ventana del viaje incoherente (%s a %s): se ignora.",
            _a_texto(llegada, 0)[:5], _a_texto(salida, 0)[:5],
        )
        llegada = salida = None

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

    # Puntos que el plan ya ocupa, agrupados POR TIPO. El relleno no debe
    # reponer un sitio que ya está presente con otro nombre y las mismas
    # coordenadas, pero un restaurante y un monumento vecinos son cosas
    # distintas aunque compartan acera.
    puntos_ocupados: dict[str, list[tuple[float, float]]] = {}
    for actividades_dia in dias_sin_repes.values():
        for actividad_previa in actividades_dia:
            tipo_previo = actividad_previa.get("tipo", "")
            if tipo_previo not in _TIPOS_CON_DEDUP_POSICION:
                continue
            coords_previas = _coordenadas_fiables(
                actividad_previa.get("nombre", ""), mapa_coords
            )
            if coords_previas is not None:
                puntos_ocupados.setdefault(tipo_previo, []).append(coords_previas)

    # Punto desde el que arranca cada día. El primero sale de donde esté el
    # turista; los siguientes, del alojamiento de la noche anterior. Es la
    # 'navegación indexada' del diseño: el origen avanza con el plan en vez de
    # quedarse clavado en el punto de la consulta inicial.
    ubicacion = state.get("ubicacion_actual") or {}
    origen_dia: tuple[float, float] | None = (
        (ubicacion["lat"], ubicacion["lon"])
        if ubicacion.get("lat") is not None and ubicacion.get("lon") is not None
        else None
    )

    for indice, (dia, actividades) in enumerate(dias_sin_repes.items()):
        es_primero = indice == 0
        es_ultimo  = indice == len(nombres_dias) - 1

        inicio_dia = llegada if (es_primero and llegada is not None) else _INICIO_JORNADA
        fin_dia    = salida  if (es_ultimo  and salida  is not None) else _FIN_DIA

        # El cupo lo limitan dos cosas: el tiempo que da el día y lo que queda
        # en el catálogo. Sin lo segundo, el reparto es glotón y los primeros
        # días se llevan todas las entidades: con seis paradas diarias y doce
        # lugares disponibles, el domingo de un fin de semana se quedaba con
        # una sola visita y, por la regla de más visitas que comidas, sin
        # almuerzo ni cena. Se reparte a partes iguales entre los días que
        # faltan.
        dias_restantes = len(nombres_dias) - indice
        lugares_libres = sum(
            1 for candidato in candidatos
            if candidato.get("tipo") == "lugar"
            and normalizar_nombre_entidad(candidato.get("nombre", "")) not in usados
        )
        ya_en_el_dia = sum(1 for a in actividades if a.get("tipo") == "lugar")
        reparto_justo = ya_en_el_dia + lugares_libres // max(1, dias_restantes)

        cupo = min(
            _cupo_visitas(
                list(actividades), candidatos, duraciones_visita, inicio_dia, fin_dia
            ),
            max(1, reparto_justo),
        )
        completadas, anadidas = _completar_dia(
            list(actividades), candidatos, usados, rechazadas,
            mapa_coords, puntos_ocupados, cupo,
        )
        anadidas_totales += anadidas

        corregidas, correcciones = _reconstruir_dia(
            completadas, inicio_dia, fin_dia, mapa_coords, origen_dia,
            duraciones_visita,
        )
        dias_corregidos[dia] = corregidas
        correcciones_totales.extend(f"{dia}: {c}" for c in correcciones)

        # El día siguiente empieza donde acabó este.
        for actividad in reversed(corregidas):
            coords = _coordenadas_fiables(actividad.get("nombre", ""), mapa_coords)
            if coords is not None:
                origen_dia = coords
                break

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
    tramos = _recalcular_distancias(dias_corregidos, mapa_coords)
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

    # La última parada del plan queda como ubicación del turista. Así, una
    # pregunta de seguimiento al agente geo ("¿y dónde ceno?") mide desde donde
    # termina el itinerario y no desde el punto en el que se pidió el plan.
    # El plan que ve el turista es este, no el borrador del planificador, así
    # que el mensaje que lo anuncia se rehace aquí con el recuento definitivo.
    # Va con el MISMO id que emitió el planificador: 'add_messages' sustituye
    # el mensaje en lugar de añadir uno nuevo. Sin esto, el aviso hablaba de
    # las 4 paradas del borrador mientras el panel mostraba las 21 finales.
    salida_estado: dict = {
        "itinerario_actual": {**itinerario, "dias": dias_corregidos},
        # Las correcciones salen al estado además de al log: son la medida de
        # cuánto tiene que rehacer la arquitectura de lo que devuelve el
        # modelo, y la evaluación las compara entre modelos.
        "correcciones_validador": correcciones_totales,
        "messages": [AIMessage(
            content=resumen_itinerario(
                itinerario.get("destino", "Jaén"),
                dias_corregidos,
                actualizado=bool(itinerario.get("edicion")),
            ),
            id=ID_MENSAJE_ITINERARIO,
        )],
    }

    ultima = _ultima_parada_ubicable(dias_corregidos, mapa_coords)
    if ultima is not None:
        nombre_ultima, (lat_ultima, lon_ultima) = ultima
        salida_estado["ubicacion_actual"] = {
            "lat":    lat_ultima,
            "lon":    lon_ultima,
            "nombre": nombre_ultima,
            "origen": "itinerario",
        }
        logger.info(
            "[ValidatorAgent] Ubicación avanzada a la última parada: '%s'.",
            nombre_ultima,
        )

    return salida_estado
