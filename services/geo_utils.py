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
