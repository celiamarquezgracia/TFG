import math

RADIO_TIERRA_KM = 6371.0

# Marco geográfico de Jaén y su término municipal, generoso a propósito para no
# dejar fuera la periferia (Jabalcuz, Puente Tablas, Los Cañones).
#
# No es una comodidad: la geocodificación con Nominatim dejó doce entidades con
# coordenadas que no les corresponden. La Plaza de la Constitución, que es una
# de las plazas más céntricas, figura a más de treinta kilómetros, y el Antiguo
# Hospital San Juan de Dios cae en Córdoba. Tomar una de esas como punto de
# referencia, o medir un tramo del itinerario contra ella, produce distancias
# que no significan nada.
#
# Queda fuera la Vía verde del aceite, una ruta de 120 km cuyo punto indexado es
# arbitrario de todas formas. Si en el futuro se quieren itinerarios de
# provincia, hay que ampliar el marco.
BBOX_JAEN: tuple[float, float, float, float] = (37.68, 37.86, -3.90, -3.70)


# Cerro de Santa Catalina: el castillo, el mirador de la Cruz, el Parador y su
# restaurante, y el Horno de Salvador en la carretera de subida.
#
# POR QUE HACE FALTA DELIMITARLO
# Todas las distancias del sistema son geodésicas: la fórmula de Haversine da
# la línea recta entre dos coordenadas, sin calles ni pendientes. En el casco
# histórico la aproximación es aceptable, porque el trazado es más o menos
# regular y llano. Entre el cerro y la ciudad no lo es en absoluto: hay unos
# 200 metros de desnivel y una carretera de curvas, de modo que los 876 metros
# en línea recta que separan la Catedral del Castillo se traducían en un
# "unos 11 minutos a pie" que nadie puede cumplir.
#
# Marcar la zona permite avisar de esos tramos sin salir a pedirle la ruta a
# un servicio externo, que añadiría una llamada de red en cada respuesta.
# Es una limitación conocida y acotada, no un cálculo correcto: la alternativa
# buena es un motor de rutas sobre el callejero (OSRM o similar).
CERRO_SANTA_CATALINA: tuple[float, float, float, float] = (
    37.7640, 37.7700, -3.8100, -3.7960
)


def en_cerro_santa_catalina(lat, lon) -> bool:
    """
    Indica si un punto está en el cerro de Santa Catalina.

    Parámetros
    ----------
    lat, lon : float  Coordenadas del punto.

    Retorna
    -------
    bool  True si el punto está en el cerro.
    """
    if lat is None or lon is None:
        return False
    lat_min, lat_max, lon_min, lon_max = CERRO_SANTA_CATALINA
    return lat_min <= float(lat) <= lat_max and lon_min <= float(lon) <= lon_max


def tramo_con_cuesta(lat1, lon1, lat2, lon2) -> bool:
    """
    Indica si un tramo sube o baja del cerro de Santa Catalina.

    Solo es cierto cuando uno de los extremos está en el cerro y el otro no:
    moverse dentro del propio cerro (del castillo al mirador, 202 metros) sí
    es un paseo, y moverse por la ciudad también.

    Parámetros
    ----------
    lat1, lon1 : float  Coordenadas del origen.
    lat2, lon2 : float  Coordenadas del destino.

    Retorna
    -------
    bool  True si el tramo salva el desnivel del cerro.
    """
    return en_cerro_santa_catalina(lat1, lon1) != en_cerro_santa_catalina(lat2, lon2)


def dentro_de_jaen(lat, lon) -> bool:
    """
    Comprueba que unas coordenadas caen dentro del marco geográfico de Jaén.

    Parámetros
    ----------
    lat, lon : float  Coordenadas a comprobar.

    Retorna
    -------
    bool  True si el punto está dentro del marco admisible.
    """
    if lat is None or lon is None:
        return False
    lat_min, lat_max, lon_min, lon_max = BBOX_JAEN
    return lat_min <= float(lat) <= lat_max and lon_min <= float(lon) <= lon_max


def calcular_distancia_haversine(lat1, lon1, lat2, lon2): # Distancia haversine = distancia linea recta
    # Convertir grados a radianes
    lat1_r = math.radians(lat1)
    lat2_r = math.radians(lat2)
    dlat   = math.radians(lat2 - lat1)
    dlon   = math.radians(lon2 - lon1)

    a = (
        math.sin(dlat / 2) ** 2
        + math.cos(lat1_r) * math.cos(lat2_r) * math.sin(dlon / 2) ** 2
    )

    c = 2 * math.asin(math.sqrt(a))

    return RADIO_TIERRA_KM * c
