"""
services/resolutor_ubicacion.py
================================
Resolución del punto de referencia geográfico que el turista nombra al hablar.

POR QUÉ EXISTE ESTE MÓDULO
--------------------------
'ubicacion_actual' nació en el estado del grafo como si fuera un dato vivo,
pero ningún nodo llegó a escribirlo nunca: se quedaba con el valor de
'estado_inicial()' —la Plaza de Santa María— durante toda la conversación.
El efecto medido: ante "¿dónde puedo comer cerca del Parque del Bulevar?" el
agente geo devolvía Grazie Mille (101 m), La Báscula (227 m) y Bagá (390 m),
que son exactamente los restaurantes más cercanos a la Catedral, a 2,25 km del
Bulevar. No era un problema de redacción, sino de ordenación: el ranking
entero estaba calculado desde el sitio equivocado.

Este módulo cierra ese hueco. Extrae del mensaje la zona o el monumento que el
turista usa como referencia y lo convierte en coordenadas reales, para que la
distancia se mida desde donde el turista dice y no desde una constante.

DECISIÓN DE DISEÑO: NI GEOCODIFICADOR NI COORDENADAS A MANO
------------------------------------------------------------
La resolución se hace **contra las entidades ya indexadas en ChromaDB**, que
traen su latitud y longitud como metadato. No se llama a Nominatim en tiempo
de respuesta (añadiría una dependencia de red y resultados no reproducibles
entre ejecuciones, justo lo que no interesa para la evaluación) y no se
escribe ni una sola coordenada a mano en este fichero: los alias de zona
apuntan a nombres de entidades reales, y las coordenadas salen de la base.

La extracción es DELIBERADAMENTE PERMISIVA y la resolución ESTRICTA. Es más
barato extraer de más y no encontrar nada (se cae al repliegue) que dejar
escapar una zona que el turista sí había nombrado.

DOS PASADAS DE EXTRACCIÓN
-------------------------
Con marcadores locativos solos no basta. Medido en conversación real: el
turista escribió "Conde Duque, quiero un restaurante cerca de ahí" y el
sistema no vio ninguna referencia —el marcador "cerca de" iba seguido de un
deíctico y el nombre estaba al principio, sin marcador delante—, así que
arrastró el Parque del Bulevar del turno anterior. Resultado: distancias de
184 m y 315 m medidas desde el Bulevar mientras la respuesta hablaba de la
plaza Conde Duque, que está a 1,95 km. Silenciosamente incorrecto, que es
peor que equivocarse a la vista.

Por eso hay una segunda pasada: si los marcadores no dan nada, se recorre el
mensaje entero buscando el nombre más largo que case con una entidad
indexada. Esta pasada es más restrictiva a propósito (exige dos palabras, o
una sola si es un alias conocido), porque sin marcador no hay ninguna pista
de que el turista esté señalando un sitio.
"""

import logging
import re
import unicodedata

from services.motor_busqueda_geo import (
    _VERBOS_ENVOLTORIO,
    _get_coleccion,
    normalizar_nombre_entidad,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuración
# ---------------------------------------------------------------------------

# Punto de partida cuando el turista no dice desde dónde busca. Es el que ya
# usaba 'estado_inicial()'; se repite aquí con nombre para poder mostrárselo.
PUNTO_POR_DEFECTO: dict = {
    "nombre": "el centro histórico (entorno de la Catedral y la Plaza de Santa María)",
    "lat":    37.765,
    "lon":    -3.790,
    "origen": "defecto",
}

# Marco geográfico de Jaén y su término municipal, generoso a propósito para
# no dejar fuera la periferia (Jabalcuz, Puente Tablas, Los Cañones).
#
# No es una comodidad: la geocodificación con Nominatim dejó puntos claramente
# equivocados en la base. "Plaza de la Constitución" —una plaza del centro—
# está indexada en 37,4589 / -3,9212, a más de 35 km; "Antiguo Hospital San
# Juan de Dios" cae en Córdoba. Sin este filtro, "cerca de la Plaza de la
# Constitución" ordenaría los restaurantes por su distancia a un punto perdido
# en la sierra. Descartándolo, la consulta cae al repliegue honesto.
_BBOX_JAEN: tuple[float, float, float, float] = (37.68, 37.86, -3.90, -3.70)

# Número máximo de palabras que se leen detrás de un marcador locativo.
_MAX_PALABRAS_REFERENCIA: int = 6

# Longitud máxima, en palabras, de los nombres que busca la segunda pasada.
_MAX_PALABRAS_BARRIDO: int = 5

# ---------------------------------------------------------------------------
# Marcadores locativos
# ---------------------------------------------------------------------------
# Se comparan contra el texto ya normalizado (minúsculas y sin tildes), así que
# se escriben sin acentos. El artículo va dentro del propio patrón para que la
# frase capturada empiece en el nombre del sitio.

_MARCADORES_LOCATIVOS: tuple[str, ...] = (
    r"en los alrededores de(?:l|\s+la|\s+las|\s+los)?",
    r"en la zona de(?:l|\s+la|\s+las|\s+los)?",
    r"por la zona de(?:l|\s+la|\s+las|\s+los)?",
    r"en el barrio de(?:l|\s+la)?",
    r"en el entorno de(?:l|\s+la)?",
    r"alrededor de(?:l|\s+la|\s+las|\s+los)?",
    r"a un paso de(?:l|\s+la)?",
    r"al lado de(?:l|\s+la|\s+las|\s+los)?",
    r"cerquita de(?:l|\s+la|\s+las|\s+los)?",
    r"cerca de(?:l|\s+la|\s+las|\s+los)?",
    r"cercanos? a(?:l|\s+la|\s+las|\s+los)?",
    r"proximos? a(?:l|\s+la|\s+las|\s+los)?",
    r"pegados? a(?:l|\s+la|\s+las|\s+los)?",
    r"junto a(?:l|\s+la|\s+las|\s+los)?",
    r"frente a(?:l|\s+la|\s+las|\s+los)?",
    r"en torno a(?:l|\s+la|\s+las|\s+los)?",
    r"zona de(?:l|\s+la|\s+las|\s+los)?",
    r"barrio de(?:l|\s+la)?",
    # "por el Bulevar", "por la Catedral", "comer en el centro". Son los
    # marcadores con más falsos positivos ("por la noche", "en la ciudad"), y
    # se aceptan porque las listas de palabras genéricas y temporales los
    # descartan antes de resolver.
    r"por (?:el|la|los|las)",
    r"en (?:el|la|los|las)",
)

_PATRON_MARCADORES = re.compile(
    r"(?:" + "|".join(_MARCADORES_LOCATIVOS) + r")\s+(.+)"
)

# Palabras que cierran la frase del sitio: lo que venga detrás ya no es parte
# del nombre ("cerca del castillo pero que sea barato").
_CORTES: frozenset[str] = frozenset({
    "para", "porque", "pero", "aunque", "que", "donde", "cuando", "si",
    "con", "sin", "y", "o", "u", "ni", "aunque", "mejor", "sea", "seria",
    "tenga", "este", "esten", "quiero", "queria", "busco", "buscando",
    "recomiendame", "dime", "algo", "alguno", "alguna", "cualquier",
})

# Referencias deícticas: el turista señala algo que el sistema no puede
# situar. Se rechazan en la extracción para no arrastrarlas a la resolución.
_DEICTICOS: frozenset[str] = frozenset({
    "aqui", "alli", "alla", "aca", "ahi", "eso", "esto", "aquello",
    "mi", "mis", "tu", "tus", "su", "sus", "nuestro", "nuestra",
    "me", "nos", "donde", "ese", "esa", "este", "esta",
})

# Palabras que por sí solas no identifican ningún sitio concreto. Si la frase
# capturada se reduce a estas, no hay referencia que resolver.
_GENERICAS: frozenset[str] = frozenset({
    "zona", "barrio", "sitio", "sitios", "lugar", "lugares", "parte",
    "ciudad", "pueblo", "calle", "casa", "hotel", "alojamiento",
    "restaurante", "restaurantes", "ahi", "cerca", "todo", "otra", "otro",
    "mismo", "misma", "alrededores", "entorno",
})

# Complementos de tiempo. "Quiero cenar por la noche" activa el marcador "por
# la" y captura "noche": sin esta lista, el sistema lo trataría como una zona
# que no sabe situar y le pediría al turista que concretara el barrio.
_TEMPORALES: frozenset[str] = frozenset({
    "noche", "noches", "tarde", "tardes", "manana", "mananas", "madrugada",
    "mediodia", "dia", "dias", "finde", "semana", "fin", "verano",
    "invierno", "primavera", "otono", "hoy", "ayer", "sabado", "domingo",
    "lunes", "martes", "miercoles", "jueves", "viernes", "puente", "feria",
})

# Palabras que anteceden al nombre real de la zona ("el barrio de la
# Magdalena", "la zona del Bulevar"). Se quitan para reintentar la búsqueda
# cuando la frase completa no encaja con nada.
_PREFIJOS_DE_ZONA: frozenset[str] = frozenset({
    "barrio", "zona", "entorno", "alrededores", "area", "distrito",
})

# ---------------------------------------------------------------------------
# Alias de zonas coloquiales → nombre de la entidad indexada
# ---------------------------------------------------------------------------
# El turista habla de "el Bulevar" o "el centro", no de "Parque del bulevar".
# Cada alias apunta al NOMBRE de una entidad que ya está en ChromaDB, nunca a
# coordenadas sueltas: así el mapa sigue siendo la única fuente de verdad y un
# reindexado no deja este fichero mintiendo.

_ALIAS_ZONAS: dict[str, str] = {
    "centro":               "Catedral de la Asunción",
    "centro historico":     "Catedral de la Asunción",
    "casco antiguo":        "Catedral de la Asunción",
    "casco historico":      "Catedral de la Asunción",
    "bulevar":              "Parque del bulevar",
    "expansion norte":      "Parque del bulevar",
    "castillo":             "Castillo de Santa Catalina",
    "santa catalina":       "Castillo de Santa Catalina",
    "cerro santa catalina": "Castillo de Santa Catalina",
    "magdalena":            "Iglesia de la Magdalena",
    "san ildefonso":        "Basílica de San Ildefonso",
    "san juan":             "Iglesia de San Juan",
    "san bartolome":        "Iglesia de San Bartolomé",
    "banos arabes":         "Baños Árabes",
    "mercado":              "Mercado de San Francisco",
    "seminario":            "Visitar el Parque del Seminario",
}

# Zonas que se le ofrecen al turista cuando su referencia no se ha podido
# situar. Todas resuelven de verdad: son alias de arriba comprobados en la
# prueba de regresión, no una lista decorativa.
ZONAS_SUGERIDAS: tuple[str, ...] = (
    "el centro histórico",
    "el Parque del Bulevar",
    "el Castillo de Santa Catalina",
    "el barrio de la Magdalena",
    "los Baños Árabes",
)


# ---------------------------------------------------------------------------
# Utilidades internas
# ---------------------------------------------------------------------------

def _sin_acentos(texto: str) -> str:
    """Devuelve el texto en minúsculas y sin tildes ni diacríticos."""
    return "".join(
        c for c in unicodedata.normalize("NFD", texto.lower())
        if unicodedata.category(c) != "Mn"
    )


def _dentro_de_jaen(lat: float, lon: float) -> bool:
    """Comprueba que unas coordenadas caen dentro del marco de Jaén."""
    lat_min, lat_max, lon_min, lon_max = _BBOX_JAEN
    return lat_min <= lat <= lat_max and lon_min <= lon <= lon_max


def _nombre_presentable(nombre: str) -> str:
    """
    Quita el verbo con que las guías envuelven el nombre de una entidad.

    Los nombres llegan de las fuentes scrapeadas tal como titulaban ellas, y
    varios empiezan por el verbo ("Visitar el Parque del Seminario", "Pasear
    por la Plaza de Santa María"). Este nombre se le enseña al turista en la
    respuesta, así que conviene enseñárselo limpio; la clave canónica ya se
    ocupa aparte de que ambas formas casen.

    Parámetros
    ----------
    nombre : str  Nombre tal cual viene en los metadatos de ChromaDB.

    Retorna
    -------
    str  Nombre sin el verbo envoltorio ni el artículo que le sigue.
    """
    limpio = nombre.strip()

    for verbo in _VERBOS_ENVOLTORIO:
        if _sin_acentos(limpio).startswith(verbo + " "):
            limpio = limpio[len(verbo) + 1:].strip()
            break

    limpio = re.sub(r"^(?:el|la|los|las)\s+", "", limpio, flags=re.I)

    # Coletillas de las guías: "Puerta del Ángel, uno de los lugares que ver".
    limpio = re.sub(r",\s*(?:y\s+)?un[oa]\s+de\s+l[oa]s\s+.*$", "", limpio, flags=re.I)

    return limpio.strip() or nombre


# ---------------------------------------------------------------------------
# 1. Extracción de la frase locativa
# ---------------------------------------------------------------------------

def extraer_referencia_locativa(texto: str) -> str | None:
    """
    Devuelve la zona o el monumento que el turista usa como referencia.

    Busca un marcador locativo ("cerca del", "en la zona de", "junto a"...) y
    se queda con las palabras que vienen detrás, hasta que aparece una palabra
    que ya no puede formar parte del nombre de un sitio o se agota el límite.

    No comprueba si el sitio existe: eso es trabajo de
    'resolver_punto_referencia'. Aquí se prefiere capturar de más.

    Parámetros
    ----------
    texto : str  Mensaje del turista, tal cual.

    Retorna
    -------
    str | None
        Frase con el sitio de referencia, o None si el mensaje no nombra
        ninguno o solo señala algo que el sistema no puede situar
        ("cerca de aquí", "cerca de mi hotel").
    """
    if not texto:
        return None

    normalizado = _sin_acentos(texto)

    # La puntuación cierra la frase igual que una palabra de corte.
    normalizado = re.sub(r"[¿?¡!.,;:()]+", " | ", normalizado)

    coincidencia = _PATRON_MARCADORES.search(normalizado)
    if not coincidencia:
        return None

    palabras: list[str] = []
    for palabra in coincidencia.group(1).split():
        if palabra == "|" or palabra in _CORTES:
            break
        if len(palabras) >= _MAX_PALABRAS_REFERENCIA:
            break
        palabras.append(palabra)

    if not palabras:
        return None

    # "cerca de aquí", "cerca de mi hotel": hay marcador, pero lo que sigue no
    # es un sitio del mapa.
    if palabras[0] in _DEICTICOS:
        return None

    referencia = " ".join(palabras).strip()

    # Frases que se quedan en lo genérico ("en la zona", "por la ciudad") o
    # que en realidad hablan de cuándo, no de dónde ("por la noche").
    if all(p in _GENERICAS or p in _DEICTICOS or p in _TEMPORALES for p in palabras):
        return None

    return referencia or None


# ---------------------------------------------------------------------------
# 2. Mapa de referencias (entidades indexadas con coordenadas válidas)
# ---------------------------------------------------------------------------

# Se construye una sola vez por proceso: recorrer los 550 documentos de la
# colección en cada turno sería tirar el trabajo, y el contenido no cambia
# mientras la app está viva.
_mapa_referencias: dict[str, dict] | None = None

# Claves de entidades que existen en la colección pero cuyas coordenadas caen
# fuera de Jaén. Lo rellena '_construir_mapa_referencias'.
_claves_fuera_de_jaen: set[str] = set()


def _construir_mapa_referencias() -> dict[str, dict]:
    """
    Devuelve {clave canónica → {nombre, tipo, lat, lon}} de toda la colección.

    Se diferencia de 'construir_mapa_coordenadas' del motor en dos cosas que
    aquí hacen falta: conserva el TIPO de la entidad (para preferir un
    monumento o un parque antes que un restaurante como punto de referencia) y
    descarta las coordenadas que caen fuera de Jaén.

    Retorna
    -------
    dict[str, dict]  Mapa de referencias. Vacío si ChromaDB no responde.
    """
    try:
        coleccion  = _get_coleccion()
        resultados = coleccion.get(include=["metadatas"])
    except Exception as exc:
        logger.warning("[Resolutor] No se pudo leer la colección: %s", exc)
        return {}

    mapa: dict[str, dict] = {}
    descartadas: set[str] = set()

    for meta in resultados.get("metadatas", []):
        nombre = meta.get("nombre_entidad", "")
        lat    = meta.get("latitud")
        lon    = meta.get("longitud")

        if not nombre or lat is None or lon is None:
            continue

        lat, lon = float(lat), float(lon)
        if not _dentro_de_jaen(lat, lon):
            # Se anota la clave, no se olvida sin más: si el turista nombra
            # justo una de estas, hay que poder decirle que el sitio se
            # conoce pero sus coordenadas no sirven, en vez de callarse y
            # medir las distancias desde donde quedara el turno anterior.
            clave_fuera = normalizar_nombre_entidad(nombre)
            if clave_fuera:
                descartadas.add(clave_fuera)
            continue

        clave = normalizar_nombre_entidad(nombre)
        if clave and clave not in mapa:
            mapa[clave] = {
                "nombre": _nombre_presentable(nombre),
                "tipo":   meta.get("tipo", ""),
                "lat":    lat,
                "lon":    lon,
            }

    global _claves_fuera_de_jaen
    _claves_fuera_de_jaen = descartadas

    logger.info(
        "[Resolutor] Mapa de referencias: %d entidades (%d con coordenadas "
        "fuera de Jaén, descartadas).",
        len(mapa), len(descartadas),
    )
    return mapa


def obtener_mapa_referencias(recargar: bool = False) -> dict[str, dict]:
    """
    Devuelve el mapa de referencias, construyéndolo la primera vez.

    Parámetros
    ----------
    recargar : bool  Fuerza reconstruir el mapa (útil tras reindexar).

    Retorna
    -------
    dict[str, dict]  Mapa {clave canónica → {nombre, tipo, lat, lon}}.
    """
    global _mapa_referencias
    if _mapa_referencias is None or recargar:
        _mapa_referencias = _construir_mapa_referencias()
    return _mapa_referencias


# ---------------------------------------------------------------------------
# 3. Resolución: frase → coordenadas
# ---------------------------------------------------------------------------

def _buscar_en_mapa(clave: str, mapa: dict[str, dict]) -> dict | None:
    """
    Localiza la entidad que mejor encaja con una clave canónica.

    La coincidencia por subcadena que usa 'buscar_coordenadas' no sirve aquí:
    con ella "bulevar" casaba con "almirez bulevar" (un restaurante) tan bien
    como con "parque bulevar", y el punto de referencia salía de un local en
    vez de la zona. Se compara por TOKENS y se ordena el resultado:

      1. las entidades de tipo 'lugar' primero — un parque, una plaza o un
         monumento son referencias urbanas; un restaurante rara vez lo es;
      2. entre ellas, la que menos palabras sobrantes añade.

    Parámetros
    ----------
    clave : str   Clave canónica de la frase del turista.
    mapa  : dict  Mapa devuelto por 'obtener_mapa_referencias'.

    Retorna
    -------
    dict | None  Entidad {nombre, tipo, lat, lon}, o None si no encaja ninguna.
    """
    if not clave:
        return None

    if clave in mapa:
        return mapa[clave]

    tokens_consulta = set(clave.split())
    if not tokens_consulta:
        return None

    # Al menos una palabra con contenido: con tokens de 2-3 letras el conjunto
    # casa con demasiadas entidades por puro azar.
    if not any(len(t) >= 4 for t in tokens_consulta):
        return None

    candidatas: list[tuple[int, int, str, dict]] = []
    for clave_mapa, entidad in mapa.items():
        tokens_mapa = set(clave_mapa.split())
        if tokens_consulta <= tokens_mapa:
            candidatas.append((
                0 if entidad["tipo"] == "lugar" else 1,   # preferir lugares
                len(tokens_mapa - tokens_consulta),       # menos sobrantes
                clave_mapa,                               # desempate estable
                entidad,
            ))

    if not candidatas:
        return None

    candidatas.sort(key=lambda c: (c[0], c[1], c[2]))
    return candidatas[0][3]


def _barrer_nombres_del_mensaje(
    texto: str,
    mapa: dict[str, dict],
) -> tuple[str, str, dict] | None:
    """
    Busca en todo el mensaje el nombre más largo que case con una entidad.

    Es la segunda pasada, la que se usa cuando ningún marcador locativo ha
    dado resultado. Recorre los grupos de palabras consecutivas del mensaje
    —sin cruzar comas ni signos de puntuación, que separan ideas— y se queda
    con el más largo que resuelva; a igual longitud, el que aparece antes.

    Al no haber marcador, no hay ninguna señal de que el turista esté
    señalando un sitio, así que se exige más para dar algo por bueno: dos
    palabras como mínimo, o una sola si es un alias conocido o el nombre
    exacto de una entidad. Sin esa condición, un "quiero cenar en una iglesia"
    acabaría fijando como referencia una iglesia cualquiera de las nueve que
    hay indexadas.

    Parámetros
    ----------
    texto : str   Mensaje del turista, tal cual.
    mapa  : dict  Mapa devuelto por 'obtener_mapa_referencias'.

    Retorna
    -------
    tuple[str, str, dict | None] | None
        (mención, clave canónica, entidad). La entidad es None cuando el
        nombre corresponde a una entidad conocida pero con las coordenadas
        fuera de Jaén. None del todo si el mensaje no nombra ningún sitio.
    """
    normalizado = _sin_acentos(texto)

    # Grupos de palabras candidatos, del más largo al más corto y, a igual
    # longitud, de izquierda a derecha. La puntuación corta: "Conde Duque,
    # quiero un restaurante" son dos ideas y un grupo no cruza de una a otra.
    candidatos: list[tuple[int, int, str, str]] = []

    for segmento in re.split(r"[¿?¡!.,;:()\n]+", normalizado):
        palabras = segmento.split()

        for longitud in range(min(_MAX_PALABRAS_BARRIDO, len(palabras)), 0, -1):
            for inicio in range(len(palabras) - longitud + 1):
                grupo = palabras[inicio:inicio + longitud]

                if all(
                    p in _GENERICAS or p in _DEICTICOS or p in _TEMPORALES
                    or p in _CORTES
                    for p in grupo
                ):
                    continue

                mencion = " ".join(grupo)
                clave   = normalizar_nombre_entidad(mencion)
                if not clave:
                    continue

                # Una sola palabra solo vale si es un alias conocido o el
                # nombre exacto de una entidad.
                if (
                    len(clave.split()) < 2
                    and clave not in _ALIAS_ZONAS
                    and clave not in mapa
                    and clave not in _claves_fuera_de_jaen
                ):
                    continue

                candidatos.append((longitud, -inicio, mencion, clave))

    candidatos.sort(reverse=True)

    # Primero se busca algo utilizable; solo si no hay nada se mira si el
    # turista ha nombrado una entidad de las que tienen las coordenadas mal.
    for _, _, mencion, clave in candidatos:
        alias   = _ALIAS_ZONAS.get(clave)
        entidad = _buscar_en_mapa(
            normalizar_nombre_entidad(alias) if alias else clave, mapa
        )
        if entidad is not None:
            return mencion, clave, entidad

    for _, _, mencion, clave in candidatos:
        if clave in _claves_fuera_de_jaen:
            return mencion, clave, None

    return None


def resolver_punto_referencia(texto: str) -> dict | None:
    """
    Convierte el mensaje del turista en un punto de referencia con coordenadas.

    Encadena los dos pasos anteriores: extrae la frase locativa y la busca
    entre las entidades indexadas, pasando antes por la tabla de alias para
    que "el Bulevar" o "el centro" lleguen a la entidad que les corresponde.

    Parámetros
    ----------
    texto : str  Mensaje del turista, tal cual.

    Retorna
    -------
    dict | None
        - None                       : el mensaje no nombra ninguna referencia.
        - {'resuelto': False, ...}   : la nombra, pero no se ha podido situar.
        - {'resuelto': True, 'nombre', 'lat', 'lon', 'clave', 'mencion'}
                                     : referencia situada en el mapa.
    """
    mapa    = obtener_mapa_referencias()
    mencion = extraer_referencia_locativa(texto)

    # Segunda pasada: sin marcador locativo, o con uno que solo apuntaba a un
    # deíctico ("cerca de ahí"), el nombre del sitio puede estar en cualquier
    # parte del mensaje.
    if not mencion:
        barrido = _barrer_nombres_del_mensaje(texto, mapa)
        if barrido is None:
            return None

        mencion, clave, entidad = barrido

        if entidad is None:
            logger.info(
                "[Resolutor] %r (barrido) conocida, pero con coordenadas "
                "fuera de Jaén.", mencion,
            )
            return {
                "resuelto":         False,
                "mencion":          mencion,
                "clave":            clave,
                "coords_invalidas": True,
            }

        logger.info(
            "[Resolutor] %r (barrido del mensaje) → '%s' (%.5f, %.5f)",
            mencion, entidad["nombre"], entidad["lat"], entidad["lon"],
        )
        return {
            "resuelto": True,
            "nombre":   entidad["nombre"],
            "lat":      entidad["lat"],
            "lon":      entidad["lon"],
            "clave":    normalizar_nombre_entidad(entidad["nombre"]),
            "mencion":  mencion,
        }

    clave = normalizar_nombre_entidad(mencion)

    # Se prueban dos formas de la clave: la completa y la misma sin el
    # sustantivo de zona que la encabeza. "El barrio de la Magdalena" queda en
    # "barrio magdalena", que no es ninguna entidad ni ningún alias; sin este
    # segundo intento, una referencia perfectamente resoluble se perdía.
    claves: list[str] = [clave]

    sin_prefijo = " ".join(t for t in clave.split() if t not in _PREFIJOS_DE_ZONA)
    if sin_prefijo and sin_prefijo != clave:
        claves.append(sin_prefijo)

    # Y una tercera forma sin el gentilicio. 'normalizar_nombre_entidad' solo
    # quita "jaen" cuando quedan al menos dos palabras con contenido —para no
    # convertir "Hotel Jaén" en el genérico "hotel"—, así que "el centro de
    # Jaén" se quedaba en "centro jaen" y no llegaba al alias "centro". El
    # turista dice el nombre de la ciudad con toda naturalidad.
    for base in list(claves):
        sin_jaen = " ".join(t for t in base.split() if t != "jaen")
        if sin_jaen and sin_jaen not in claves:
            claves.append(sin_jaen)

    entidad = None
    for candidata in claves:
        # Alias coloquial → nombre real de la entidad indexada.
        nombre_alias = _ALIAS_ZONAS.get(candidata)
        if nombre_alias:
            candidata = normalizar_nombre_entidad(nombre_alias)

        entidad = _buscar_en_mapa(candidata, mapa)
        if entidad is not None:
            clave = candidata
            break

    if entidad is None:
        # Distinguir "no lo conozco" de "lo conozco, pero está mal
        # geocodificado" permite darle al turista un motivo de verdad.
        coords_invalidas = any(c in _claves_fuera_de_jaen for c in claves)
        logger.info(
            "[Resolutor] Referencia no situada: %r (%s)",
            mencion,
            "coordenadas fuera de Jaén" if coords_invalidas else "desconocida",
        )
        return {
            "resuelto":         False,
            "mencion":          mencion,
            "clave":            clave,
            "coords_invalidas": coords_invalidas,
        }

    logger.info(
        "[Resolutor] %r → '%s' (%.5f, %.5f)",
        mencion, entidad["nombre"], entidad["lat"], entidad["lon"],
    )
    return {
        "resuelto": True,
        "nombre":   entidad["nombre"],
        "lat":      entidad["lat"],
        "lon":      entidad["lon"],
        "clave":    normalizar_nombre_entidad(entidad["nombre"]),
        "mencion":  mencion,
    }
