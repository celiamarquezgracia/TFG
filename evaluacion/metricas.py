"""
evaluacion/metricas.py
=======================
Métricas automáticas, sin juez.

POR QUÉ SIN JUEZ
-----------------
Pedirle a un modelo grande que puntúe las respuestas mide, en buena parte, al
juez. Ya hay una medición de eso en el proyecto: con el mismo conjunto y el
mismo protocolo, GPT-OSS-120b y Gemma dan precisiones alrededor de 0,95
mientras Apertus-8B se queda en 0,75. Si el juez varía tanto, las diferencias
pequeñas entre dos arquitecturas no se distinguen de su ruido.

Todo lo que se mide aquí se comprueba contra ChromaDB o contra el reloj:

  - MENCIONES FUERA DE LA BASE: nombres de sitios que aparecen en la respuesta
    y no están indexados.
  - DISTANCIA AL PUNTO DE REFERENCIA: cuánto se aleja de verdad lo que
    recomienda de la zona por la que preguntó el turista.
  - VALIDEZ ESTRUCTURAL DEL PLAN: siete comprobaciones sobre el itinerario.

QUÉ NO MIDEN
-------------
Si la respuesta es buena. Un plan puede pasar las siete comprobaciones y ser
aburrido, y una respuesta puede nombrar solo entidades reales y equivocarse en
el dato, que es un fallo documentado de este modelo (con un chunk que decía
"bombardeada en la guerra civil" respondió "durante la Segunda Guerra
Mundial"). Eso lo mide la fidelidad de RAGAS, que necesita juez.
"""

import logging
import re
import unicodedata

from services.geo_utils import calcular_distancia_haversine, dentro_de_jaen
from services.motor_busqueda_geo import _get_coleccion, normalizar_nombre_entidad

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Inventario de entidades indexadas
# ---------------------------------------------------------------------------

_inventario: dict[str, dict] | None = None


def inventario_entidades(recargar: bool = False) -> dict[str, dict]:
    """
    Devuelve todas las entidades de ChromaDB indexadas por su clave canónica.

    Se diferencia de `construir_mapa_coordenadas` del motor en que conserva las
    entidades SIN coordenadas. Aquí hacen falta: una respuesta que nombre la
    Judería de Jaén no está inventándose nada, aunque de la Judería no se sepa
    dónde cae.

    Parámetros
    ----------
    recargar : bool, opcional
        Fuerza reconstruir el inventario (útil tras reindexar).

    Retorna
    -------
    dict[str, dict]
        {clave canónica → {'nombre', 'tipo', 'lat', 'lon'}}. 'lat' y 'lon' son
        None cuando la entidad no tiene coordenadas utilizables.
    """
    global _inventario

    if _inventario is not None and not recargar:
        return _inventario

    inventario: dict[str, dict] = {}
    try:
        datos = _get_coleccion().get(include=["metadatas"])
    except Exception as exc:
        logger.error("[Métricas] No se pudo leer ChromaDB: %s", exc)
        _inventario = {}
        return _inventario

    for meta in datos["metadatas"]:
        nombre = (meta or {}).get("nombre_entidad")
        if not nombre:
            continue

        clave = normalizar_nombre_entidad(nombre)
        if not clave:
            continue

        entrada = inventario.setdefault(clave, {
            "nombre": nombre,
            "tipo":   (meta or {}).get("tipo", ""),
            "lat":    None,
            "lon":    None,
        })

        # Los chunks de una misma entidad no siempre traen coordenadas: se
        # inyectaron como metadato al indexar y algunos quedaron sin ellas.
        # Basta con que las traiga uno.
        lat = (meta or {}).get("latitud")
        lon = (meta or {}).get("longitud")
        if entrada["lat"] is None and lat is not None and lon is not None:
            if dentro_de_jaen(lat, lon):
                entrada["lat"] = lat
                entrada["lon"] = lon

    _inventario = inventario
    logger.info("[Métricas] Inventario: %d entidades.", len(inventario))
    return _inventario


# ---------------------------------------------------------------------------
# Extracción de nombres de sitios en una respuesta
# ---------------------------------------------------------------------------
# Se reconocen solo las menciones que empiezan por un sustantivo de tipo
# ("la Catedral de Jaén", "el Restaurante Casa Antonio"). Es una decisión
# consciente: extraer cualquier secuencia de palabras en mayúscula devuelve
# medio texto, porque el español pone en mayúscula el principio de cada frase.
# A cambio, se dejan sin contar las menciones que no llevan el sustantivo
# delante ("Bagá", "Lizaderas"), así que la cifra es un mínimo, no un total.
#
# Fuera de la lista quedan a propósito las vías urbanas —calle, avenida,
# carretera, paseo, plaza mayor de una dirección postal—: forman parte de las
# direcciones que traen los chunks de restaurantes y hoteles, y no son
# entidades que el sistema pueda inventarse.

_SUSTANTIVOS_TIPO: tuple[str, ...] = (
    "catedral", "basilica", "basílica", "iglesia", "ermita", "convento",
    "monasterio", "santuario", "capilla", "camarin", "camarín",
    "museo", "palacio", "castillo", "torre", "arco", "puerta", "muralla",
    "banos", "baños", "refugio", "yacimiento", "mercado", "teatro",
    "mirador", "parque", "jardin", "jardín", "barrio", "juderia", "judería",
    "fuente", "monumento", "cerro", "hospital",
    "restaurante", "hotel", "hostal", "parador", "albergue", "apartamentos",
    "taberna", "meson", "mesón", "cerveceria", "cervecería", "gastrobar",
    "bar", "cafeteria", "cafetería", "pizzeria", "pizzería", "asador",
)

_TOKEN_PROPIO = r"[A-ZÁÉÍÓÚÜÑ][A-Za-zÁÉÍÓÚÜÑáéíóúüñ'·]*"

# Las conjunciones se quedan fuera a propósito. Con "y" dentro, la frase
# "la Catedral de Jaén y los Baños Árabes" se leía como UNA sola mención, y las
# dos entidades se perdían de golpe. Sin ella, la segunda vuelve a empezar por
# su propio sustantivo de tipo y se cuenta aparte. Lo único que se paga es que
# una entidad con "y" en el nombre —"Baños Árabes y Palacio de
# Villardompardo"— se detecta como dos menciones, y las dos son reales.
_ENLACE      = r"(?:de|del|la|las|el|los|al|a)"

_PATRON_MENCION = re.compile(
    r"\b(?i:" + "|".join(_SUSTANTIVOS_TIPO) + r")"
    rf"(?:\s+(?:{_ENLACE}\s+)*{_TOKEN_PROPIO})+"
)

# Coletillas que el patrón arrastra por venir en mayúscula detrás del nombre.
# "el Castillo de Santa Catalina Este" sale de "...Santa Catalina. Este mirador
# ofrece...", porque el punto no siempre está pegado al nombre.
_ARRASTRES: frozenset[str] = frozenset({
    "este", "esta", "estos", "estas", "ese", "esa", "aqui", "aquí", "alli",
    "allí", "es", "son", "esta", "está", "tambien", "también", "ademas",
    "además", "para", "por", "desde", "hasta", "aunque", "si", "no", "en",
    "un", "una", "su", "sus", "te", "puedes", "podras", "podrás", "luego",
    "despues", "después", "finalmente", "recuerda", "ten", "lo", "le",
})


def _limpiar_arrastre(mencion: str) -> str:
    """Quita del final las palabras que continúan la frase, no el nombre."""
    palabras = mencion.split()
    while len(palabras) > 1 and palabras[-1].lower() in _ARRASTRES:
        palabras.pop()
    return " ".join(palabras)


def extraer_menciones(texto: str) -> list[str]:
    """
    Localiza los sitios que nombra una respuesta.

    Parámetros
    ----------
    texto : str
        Respuesta del asistente, tal cual la lee el turista.

    Retorna
    -------
    list[str]
        Menciones encontradas, sin repetir y en orden de aparición.
    """
    if not texto:
        return []

    vistas: dict[str, str] = {}
    for bruto in _PATRON_MENCION.findall(texto):
        mencion = _limpiar_arrastre(bruto.strip())

        # Una sola palabra detrás del sustantivo de tipo puede ser genérica
        # ("el Museo", "un Restaurante"); dos ya identifican un sitio.
        if len(mencion.split()) < 2:
            continue

        clave = normalizar_nombre_entidad(mencion)
        if clave and clave not in vistas:
            vistas[clave] = mencion

    return list(vistas.values())


# ---------------------------------------------------------------------------
# Correspondencia con las entidades indexadas
# ---------------------------------------------------------------------------

def _tokens_con_contenido(clave: str) -> set[str]:
    """Palabras de una clave canónica que sirven para comparar."""
    return {t for t in clave.split() if len(t) > 2}


# Ciudades que el modelo puede nombrar al irse de Jaén. Hacen falta por una
# consecuencia inesperada de 'normalizar_nombre_entidad': para que todas las
# variantes de la catedral compartan clave, cualquier nombre que empiece por
# "catedral" se reduce a "catedral de jaen". Sirve para deduplicar, pero aquí
# convertía "la Catedral de Sevilla" en un acierto. Se comprueba aparte que la
# mención no nombre otra ciudad distinta de la entidad con la que ha casado.
#
# Baeza y Cazorla están en la lista aunque tengan entidades propias indexadas:
# la comprobación solo salta cuando la entidad encontrada NO las menciona.
_OTRAS_CIUDADES: frozenset[str] = frozenset({
    "sevilla", "cordoba", "granada", "malaga", "cadiz", "almeria", "huelva",
    "madrid", "toledo", "barcelona", "valencia", "murcia", "zaragoza",
    "baeza", "ubeda", "cazorla", "andujar", "linares",
})


def localizar_entidad(mencion: str) -> dict | None:
    """
    Busca en el inventario la entidad a la que se refiere una mención.

    Primero por clave canónica exacta. Si no hay, por solapamiento de palabras:
    "Restaurante Casa Antonio" tiene que casar con la entidad "Casa Antonio", y
    "Baños Árabes" con "Baños Árabes y Palacio de Villardompardo". Se exige que
    las palabras con contenido de uno estén contenidas en las del otro, para no
    emparejar "Iglesia de San Juan" con "Iglesia de San Bartolomé".

    Parámetros
    ----------
    mencion : str
        Nombre tal y como aparece en la respuesta.

    Retorna
    -------
    dict | None
        La entrada del inventario, o None si esa entidad no está indexada.
    """
    inventario = inventario_entidades()
    clave      = normalizar_nombre_entidad(mencion)

    if clave in inventario:
        return None if _nombra_otra_ciudad(mencion, clave) else inventario[clave]

    tokens_mencion = _tokens_con_contenido(clave)
    if not tokens_mencion:
        return None

    mejor: dict | None = None
    mejor_sobra = 999

    for clave_entidad, entrada in inventario.items():
        tokens_entidad = _tokens_con_contenido(clave_entidad)
        if not tokens_entidad:
            continue

        if tokens_mencion <= tokens_entidad:
            sobra = len(tokens_entidad - tokens_mencion)
        elif tokens_entidad <= tokens_mencion:
            sobra = len(tokens_mencion - tokens_entidad)
        else:
            continue

        # A igualdad, se prefiere la entidad cuyo nombre se parece más al
        # mencionado: la que añade menos palabras por su cuenta.
        if sobra < mejor_sobra:
            mejor       = entrada
            mejor_sobra = sobra

    if mejor is not None and _nombra_otra_ciudad(
        mencion, normalizar_nombre_entidad(mejor["nombre"])
    ):
        return None

    return mejor


def _nombra_otra_ciudad(mencion: str, clave_entidad: str) -> bool:
    """
    True si la mención sitúa el sitio en una ciudad que la entidad no nombra.

    Parámetros
    ----------
    mencion : str
        Nombre tal y como aparece en la respuesta.
    clave_entidad : str
        Clave canónica de la entidad con la que ha casado.

    Retorna
    -------
    bool
        True cuando el emparejamiento hay que descartarlo.
    """
    # Sobre el texto en bruto, no sobre la clave canónica: la regla de la
    # catedral corta la normalización antes de tiempo y "Catedral de Sevilla"
    # sale de ella convertida en "catedral de jaen", sin rastro de Sevilla.
    ciudades_mencion = _tokens_en_bruto(mencion) & _OTRAS_CIUDADES
    tokens_entidad   = set(clave_entidad.split())

    return bool(ciudades_mencion) and not (ciudades_mencion & tokens_entidad)


def _tokens_en_bruto(texto: str) -> set[str]:
    """Palabras de un texto, en minúsculas y sin acentos."""
    sin_acentos = "".join(
        c for c in unicodedata.normalize("NFD", texto.lower())
        if unicodedata.category(c) != "Mn"
    )
    return set(re.findall(r"\w+", sin_acentos))


def menciones_fuera_de_la_base(texto: str) -> dict:
    """
    Cuenta los sitios nombrados que no existen en la base de conocimiento.

    Es la medida automática de alucinación: el sistema solo debería nombrar
    entidades que ha recuperado. Cuidado al leerla: un sitio real de Jaén que
    no esté indexado cuenta como fuera de la base, porque desde el punto de
    vista del sistema es igual de infundado.

    Parámetros
    ----------
    texto : str
        Respuesta del asistente.

    Retorna
    -------
    dict
        {'total', 'reconocidas', 'fuera', 'tasa', 'nombres_fuera'}. 'tasa' es
        None cuando la respuesta no nombra ningún sitio, que no es lo mismo que
        una tasa de cero.
    """
    menciones   = extraer_menciones(texto)
    fuera       = [m for m in menciones if localizar_entidad(m) is None]
    total       = len(menciones)

    return {
        "total":         total,
        "reconocidas":   total - len(fuera),
        "fuera":         len(fuera),
        "tasa":          (len(fuera) / total) if total else None,
        "nombres_fuera": fuera,
    }


# ---------------------------------------------------------------------------
# Distancia al punto de referencia
# ---------------------------------------------------------------------------

def distancia_a_la_referencia(
    texto: str,
    lat_ref: float,
    lon_ref: float,
    excluir: set[str] | None = None,
) -> dict:
    """
    Mide cuánto se aleja lo recomendado de la zona por la que se preguntó.

    Es la métrica que separa las dos arquitecturas en las consultas
    geográficas: la búsqueda vectorial ordena por parecido semántico y no sabe
    qué está cerca de qué, así que puede contestar con sitios correctos que
    estén al otro lado de la ciudad.

    Solo entran las entidades reconocidas y con coordenadas dentro de Jaén. Las
    que no tienen coordenadas se cuentan aparte en vez de asignarles los 999 km
    que usa el motor, que aquí distorsionarían la media.

    El sitio de referencia se descarta con `excluir`, y hay que hacerlo: al
    preguntar qué visitar cerca del Museo Íbero, el RAG de un solo paso
    contestó hablando del propio Museo Íbero. Contarlo daba cero kilómetros y
    lo dejaba como la recomendación más certera posible, cuando lo que había
    hecho era no recomendar nada. Pasó en cuatro de las diez preguntas
    geográficas.

    Parámetros
    ----------
    texto : str
        Respuesta del asistente.
    lat_ref, lon_ref : float
        Punto desde el que preguntó el turista.
    excluir : set[str] | None, opcional
        Claves canónicas que no cuentan como recomendación.

    Retorna
    -------
    dict
        {'media_km', 'maxima_km', 'localizadas', 'sin_coordenadas',
        'descartadas', 'detalle'}. 'media_km' es None si no queda ninguna
        mención que situar, que no es lo mismo que una distancia de cero.
    """
    distancias: list[tuple[str, float]] = []
    sin_coords  = 0
    descartadas = 0
    excluir     = excluir or set()

    for mencion in extraer_menciones(texto):
        entidad = localizar_entidad(mencion)
        if entidad is None:
            continue
        if normalizar_nombre_entidad(entidad["nombre"]) in excluir:
            descartadas += 1
            continue
        if entidad["lat"] is None:
            sin_coords += 1
            continue

        distancias.append((
            entidad["nombre"],
            calcular_distancia_haversine(
                lat_ref, lon_ref, entidad["lat"], entidad["lon"],
            ),
        ))

    if not distancias:
        return {
            "media_km":        None,
            "maxima_km":       None,
            "localizadas":     0,
            "sin_coordenadas": sin_coords,
            "descartadas":     descartadas,
            "detalle":         [],
        }

    valores = [d for _, d in distancias]
    return {
        "media_km":        sum(valores) / len(valores),
        "maxima_km":       max(valores),
        "localizadas":     len(valores),
        "sin_coordenadas": sin_coords,
        "descartadas":     descartadas,
        "detalle":         distancias,
    }


# ---------------------------------------------------------------------------
# Validez estructural de un itinerario
# ---------------------------------------------------------------------------
# Las mismas restricciones que impone el validador por código, comprobadas
# ahora desde fuera. El sistema completo debería cumplirlas por construcción;
# el RAG de un solo paso las cumplirá o no según lo que le salga al modelo, que
# es exactamente lo que se quiere medir.

_FRANJA_ALMUERZO = (14 * 60, 15 * 60 + 30)
_FRANJA_CENA     = (21 * 60, 22 * 60 + 30)

# Margen sobre las franjas. El validador coloca las comidas justo en ellas,
# pero al baseline no se le ha dado la regla: media hora de tolerancia evita
# contar como error una cena a las 20:45, que en España es defendible.
_TOLERANCIA_MIN = 30

_PATRON_HORA = re.compile(r"\b([01]?\d|2[0-3])[:.]([0-5]\d)\b")

# Cabecera de día. Cubre el "DÍA 1" del formateador propio y las formas en que
# el baseline titula los días cuando escribe en prosa.
_PATRON_DIA = re.compile(
    r"(?im)^[^\n]*?\b(?:d[ií]a\s+\d+"
    r"|lunes|martes|mi[eé]rcoles|jueves|viernes|s[aá]bado|domingo)\b[^\n]*$"
)


def _a_minutos(hora: str) -> int | None:
    """Convierte 'HH:MM' en minutos desde medianoche."""
    encaje = _PATRON_HORA.search(hora or "")
    if not encaje:
        return None
    return int(encaje.group(1)) * 60 + int(encaje.group(2))


def _es_comida(nombre: str, tipo: str) -> bool:
    """True si la parada es un restaurante, por su tipo o por la base."""
    if "restaurant" in (tipo or "").lower() or (tipo or "").lower() in {"comida", "almuerzo", "cena"}:
        return True
    entidad = localizar_entidad(nombre)
    return bool(entidad and entidad["tipo"] == "restaurante")


def parsear_plan_de_texto(texto: str) -> dict[str, list[dict]]:
    """
    Reconstruye un itinerario a partir de una respuesta en prosa.

    Hace falta para poder aplicarle al baseline las mismas comprobaciones que
    al sistema completo, que sí devuelve el plan estructurado. Se apoya en lo
    único que todas las variantes de redacción comparten: una cabecera por día
    y una hora al principio de cada parada.

    Parámetros
    ----------
    texto : str
        Respuesta del asistente.

    Retorna
    -------
    dict[str, list[dict]]
        {nombre del día → [{'hora', 'nombre', 'tipo'}]}. Vacío si no se
        reconoce ninguna hora, que ya es un resultado: el plan no tiene
        horario.
    """
    if not texto:
        return {}

    dias: dict[str, list[dict]] = {}
    dia_actual = None

    for linea in texto.splitlines():
        limpia = linea.strip()
        if not limpia:
            continue

        # ¿Es la cabecera de un día? Se exige que la línea no traiga hora, o
        # una parada como "10:00 — Visita del sábado" abriría un día nuevo.
        if _PATRON_DIA.match(limpia) and not _PATRON_HORA.search(limpia):
            dia_actual = re.sub(r"[#*_>\-—]+", "", limpia).strip()
            dias.setdefault(dia_actual, [])
            continue

        encaje_hora = _PATRON_HORA.search(limpia)
        if not encaje_hora:
            continue

        if dia_actual is None:
            dia_actual = "Día 1"
            dias.setdefault(dia_actual, [])

        # El nombre de la parada es lo que sigue a la hora, sin la
        # decoración de Markdown ni los separadores.
        resto  = limpia[encaje_hora.end():]
        nombre = re.sub(r"^[\s\-—–:•*_#>|]+", "", resto)
        nombre = re.sub(r"[*_`]", "", nombre).strip()
        nombre = nombre.split(".")[0].split("(")[0].strip()

        if nombre:
            dias[dia_actual].append({
                "hora":   encaje_hora.group(0).replace(".", ":"),
                "nombre": nombre,
                "tipo":   "",
            })

    return {dia: paradas for dia, paradas in dias.items() if paradas}


def validez_estructural(dias: dict[str, list[dict]], dias_esperados: int) -> dict:
    """
    Aplica las siete comprobaciones a un itinerario.

    Parámetros
    ----------
    dias : dict[str, list[dict]]
        Plan, ya sea el estructurado del sistema o el reconstruido del texto.
        Cada parada necesita 'hora' y 'nombre'; 'tipo' es opcional.
    dias_esperados : int
        Días que pedía la pregunta.

    Retorna
    -------
    dict
        Una entrada por comprobación (True/False), más 'puntuacion' con la
        fracción que se cumple y 'paradas' con el total del plan.
    """
    paradas_totales = sum(len(p) for p in dias.values())

    if not dias or paradas_totales == 0:
        return {
            "hay_plan":          False,
            "dias_correctos":    False,
            "todas_con_hora":    False,
            "orden_cronologico": False,
            "comidas_en_franja": False,
            "max_dos_comidas":   False,
            "sin_repetidas":     False,
            "paradas_existen":   False,
            "puntuacion":        0.0,
            "paradas":           0,
        }

    todas_con_hora    = True
    orden_cronologico = True
    comidas_en_franja = True
    max_dos_comidas   = True
    paradas_existen   = True
    nombres_vistos: list[str] = []

    for paradas in dias.values():
        minutos_dia: list[int] = []
        comidas_dia = 0

        for parada in paradas:
            minutos = _a_minutos(parada.get("hora", ""))
            if minutos is None:
                todas_con_hora = False
            else:
                minutos_dia.append(minutos)

            nombre = parada.get("nombre", "")
            if localizar_entidad(nombre) is None:
                paradas_existen = False

            nombres_vistos.append(normalizar_nombre_entidad(nombre))

            if _es_comida(nombre, parada.get("tipo", "")):
                comidas_dia += 1
                if minutos is not None:
                    en_almuerzo = (
                        _FRANJA_ALMUERZO[0] - _TOLERANCIA_MIN
                        <= minutos <=
                        _FRANJA_ALMUERZO[1] + _TOLERANCIA_MIN
                    )
                    en_cena = (
                        _FRANJA_CENA[0] - _TOLERANCIA_MIN
                        <= minutos <=
                        _FRANJA_CENA[1] + _TOLERANCIA_MIN
                    )
                    if not (en_almuerzo or en_cena):
                        comidas_en_franja = False

        if comidas_dia > 2:
            max_dos_comidas = False
        if minutos_dia != sorted(minutos_dia):
            orden_cronologico = False

    # El alojamiento se repite a propósito: es el mismo hotel todas las noches.
    # Contarlo como parada repetida penalizaría justo lo que impone el
    # validador, así que se descuentan las repeticiones de tipo hotel.
    repetidos = [
        clave for clave in set(nombres_vistos)
        if nombres_vistos.count(clave) > 1
        and not _es_alojamiento(clave)
    ]

    comprobaciones = {
        "hay_plan":          True,
        "dias_correctos":    len(dias) == dias_esperados,
        "todas_con_hora":    todas_con_hora,
        "orden_cronologico": orden_cronologico,
        "comidas_en_franja": comidas_en_franja,
        "max_dos_comidas":   max_dos_comidas,
        "sin_repetidas":     not repetidos,
        "paradas_existen":   paradas_existen,
    }

    superadas = sum(1 for valor in comprobaciones.values() if valor)
    return {
        **comprobaciones,
        "puntuacion": superadas / len(comprobaciones),
        "paradas":    paradas_totales,
    }


def _es_alojamiento(clave: str) -> bool:
    """True si la clave canónica corresponde a un hotel indexado."""
    entrada = inventario_entidades().get(clave)
    return bool(entrada and entrada["tipo"] == "hotel")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    inventario = inventario_entidades()
    print(f"Entidades en el inventario: {len(inventario)}")
    con_coords = sum(1 for e in inventario.values() if e["lat"] is not None)
    print(f"  con coordenadas útiles:   {con_coords}")

    ejemplo = (
        "Te recomiendo visitar la Catedral de Jaén y los Baños Árabes. "
        "Después puedes comer en el Restaurante Casa Antonio. "
        "También merece la pena el Museo de la Cerámica de Jaén."
    )
    print("\nMenciones:", extraer_menciones(ejemplo))
    print("Fuera de la base:", menciones_fuera_de_la_base(ejemplo))
