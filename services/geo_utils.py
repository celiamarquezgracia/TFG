import math

RADIO_TIERRA_KM = 6371.0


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
