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

from langchain_core.messages import HumanMessage

from services.geo_utils import calcular_distancia_haversine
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

# Ventana de actividad turística del día.
_INICIO_JORNADA = 9 * 60           # 09:00
_FIN_JORNADA    = 20 * 60 + 30     # 20:30, antes de la franja de cena

# El hotel es el cierre del día, nunca una actividad turística intermedia.
_HORA_HOTEL = 23 * 60

_PATRON_HORA = re.compile(r"(\d{1,2}):(\d{2})")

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

def _seleccionar_comidas(comidas: list[dict]) -> list[dict]:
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

    for franja in (_FRANJA_ALMUERZO, _FRANJA_CENA):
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

    Retorna
    -------
    tuple[list[dict], int]  Visitas recolocadas y número de descartes.
    """
    duracion = _DURACION_POR_TIPO["lugar"]
    traslado = _MINUTOS_TRASLADO

    bloques: list[tuple[int, int]] = [
        # Mañana: de la hora de inicio hasta el almuerzo (o hasta la cena).
        (_INICIO_JORNADA, _FRANJA_ALMUERZO[0] if hay_almuerzo else _FRANJA_CENA[0]),
    ]
    if hay_almuerzo:
        # Tarde: desde que termina el almuerzo hasta la cena (o el fin del día).
        inicio_tarde = _FRANJA_ALMUERZO[0] + _DURACION_POR_TIPO["restaurante"] + traslado
        bloques.append((inicio_tarde, _FRANJA_CENA[0] if hay_cena else _FIN_JORNADA))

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
            if not clave or clave in usados:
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

    Los chunks empiezan con una cabecera del tipo "Lugar: <nombre>." o
    "Restaurante: <nombre>." que se indexó para dar contexto al buscador. En la
    ficha de la actividad sobra: el nombre ya aparece justo encima, así que se
    quita para no repetirlo.
    """
    limpio = " ".join((texto or "").split())

    limpio = re.sub(
        r"^(Lugar|Restaurante|Hotel)\s*:\s*[^.]{0,80}\.\s*", "", limpio, flags=re.I
    )
    # Algunos chunks encadenan además "Descripción:" justo después.
    limpio = re.sub(r"^Descripci[oó]n\s*:\s*", "", limpio, flags=re.I)

    if len(limpio) <= max_caracteres:
        return limpio
    corte = limpio[:max_caracteres]
    ultimo_punto = corte.rfind(". ")
    if ultimo_punto > max_caracteres // 2:
        return corte[:ultimo_punto + 1]
    return corte.rsplit(" ", 1)[0] + "…"


def _reconstruir_dia(actividades: list[dict]) -> tuple[list[dict], list[str]]:
    """
    Aplica todas las reglas de composición a las actividades de un día.

    Parámetros
    ----------
    actividades : list[dict]  Actividades tal como las generó el LLM.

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
    comidas_ok = _seleccionar_comidas(comidas)
    if len(comidas) > len(comidas_ok):
        correcciones.append(f"{len(comidas)} comidas reducidas a {len(comidas_ok)}")

    hay_almuerzo = len(comidas_ok) >= 1
    hay_cena     = len(comidas_ok) >= 2

    # -- Regla 5: reprogramar las visitas para que no solapen ---------------
    visitas_ok, descartadas = _repartir_visitas(visitas, hay_almuerzo, hay_cena)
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
        hoteles = [c for c in candidatos if c.get("tipo") == "hotel"]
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
    for dia, actividades in dias.items():
        sin_hotel = [a for a in actividades if a.get("tipo") != "hotel"]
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

    dias_corregidos: dict[str, list[dict]] = {}
    anadidas_totales = 0

    for dia, actividades in dias_sin_repes.items():
        completadas, anadidas = _completar_dia(list(actividades), candidatos, usados)
        anadidas_totales += anadidas

        corregidas, correcciones = _reconstruir_dia(completadas)
        dias_corregidos[dia] = corregidas
        correcciones_totales.extend(f"{dia}: {c}" for c in correcciones)

    if anadidas_totales:
        correcciones_totales.append(
            f"{anadidas_totales} parada(s) añadidas desde el contexto recuperado"
        )

    # -- 4. Un único alojamiento para todas las noches ---------------------
    noches, hotel_anadido = _unificar_hotel(
        dias_corregidos,
        candidatos,
        obligatorio=_pide_alojamiento(state.get("messages") or []),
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
