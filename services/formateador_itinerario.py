import re

# Identificador del mensaje con el que se le anuncia el plan al turista.
#
# Lo emite el PLANIFICADOR y lo vuelve a emitir el VALIDADOR con el mismo id,
# de modo que el reducer 'add_messages' de LangGraph lo sustituya en lugar de
# añadir un segundo mensaje. Hace falta porque el recuento cambia entre los dos
# nodos: el planificador aprovecha muy pocas de las entidades que se le ofrecen
# —en una ejecución real, 4 actividades para un plan de tres días— y es el
# validador el que completa los días hasta las 21 paradas que acaba viendo el
# turista. Sin esta sustitución, el mensaje anunciaba 4 mientras el panel
# mostraba 21.
ID_MENSAJE_ITINERARIO: str = "itinerario-resumen"

_TIPO_EMOJI: dict[str, str] = {
    "lugar":       "🏛️",
    "restaurante": "🍴",
    "hotel":       "🏨",
}

_TIPO_ETIQUETA: dict[str, str] = {
    "lugar":       "Monumento / Actividad",
    "restaurante": "Almuerzo / Cena",
    "hotel":       "Alojamiento",
}

# Velocidad media a pie asumida para estimar el tiempo de desplazamiento
_VELOCIDAD_PASO_KM_MIN: float = 5.0 / 60.0  # 5 km/h → 0.0833 km/min

# Hueco a partir del cual se anuncia como tiempo libre. Por debajo de una hora
# es el margen normal entre dos paradas y nombrarlo solo añadiría ruido.
MINUTOS_HUECO_MINIMO: int = 60

_PATRON_HORA_FRANJA = re.compile(r"(\d{1,2}):(\d{2})")


def minutos_libres(actividad_previa, actividad, distancia_km=0.0):
    """
    Minutos de hueco entre dos paradas, descontado el desplazamiento.

    El plan reparte las visitas llenando primero la mañana, así que los días
    con visitas cortas terminan pronto por la tarde y queda un salto hasta la
    cena, que va anclada a las 21:00 por la franja española. Ese hueco no es
    un fallo —un viaje necesita ratos libres—, pero sin nombrarlo la línea de
    tiempo parecía tener un agujero.

    Se calcula sobre las horas ya asignadas y NO altera el itinerario: las
    paradas siguen siendo las que son. Es información para quien lo lee.

    Parámetros
    ----------
    actividad_previa : dict   Parada anterior, de la que se toma la hora de fin.
    actividad        : dict   Parada siguiente, de la que se toma la de inicio.
    distancia_km     : float  Distancia entre ambas, para descontar el paseo.

    Retorna
    -------
    int  Minutos libres, o 0 si no llegan al mínimo o no se pueden calcular.
    """
    fin_previa   = _minuto_de(actividad_previa.get("hora"), final=True)
    inicio_actual = _minuto_de(actividad.get("hora"), final=False)

    if fin_previa is None or inicio_actual is None:
        return 0

    hueco = inicio_actual - fin_previa
    if hueco <= 0:
        return 0

    # El paseo entre las dos paradas no es tiempo libre.
    andando = int(distancia_km / _VELOCIDAD_PASO_KM_MIN) if distancia_km else 0
    libres = hueco - andando

    return libres if libres >= MINUTOS_HUECO_MINIMO else 0


def texto_tiempo_libre(minutos):
    """
    Expresa un hueco en horas y minutos, en lenguaje corriente.

    Parámetros
    ----------
    minutos : int  Minutos libres.

    Retorna
    -------
    str  Por ejemplo "3 h 30 min libres" o "45 min libres".
    """
    horas, resto = divmod(minutos, 60)

    if horas and resto:
        return f"{horas} h {resto} min libres"
    if horas:
        return f"{horas} h {'libre' if horas == 1 else 'libres'}"
    return f"{resto} min libres"


def _minuto_de(franja, final=False):
    """Extrae el minuto de inicio o de fin de una franja "HH:MM - HH:MM"."""
    if not franja:
        return None

    horas = _PATRON_HORA_FRANJA.findall(str(franja))
    if not horas:
        return None

    indice = -1 if final else 0
    if final and len(horas) < 2:
        return None

    hora, minuto = horas[indice]
    return int(hora) * 60 + int(minuto)


def resumen_itinerario(destino, dias, actualizado=False):
    """
    Redacta el mensaje con el que se le anuncia el plan al turista.

    Vive aquí, y no en un agente, porque lo escriben dos nodos distintos: el
    planificador con su borrador y el validador con el plan definitivo, que es
    el que ve el turista en el panel. Contar en un solo sitio evita que los dos
    números se separen.

    Se habla de "paradas" y no de "actividades" para usar la misma palabra que
    la cabecera del panel lateral.

    Parámetros
    ----------
    destino     : str   Ciudad del viaje.
    dias        : dict  {nombre del día: [actividades]}.
    actualizado : bool  True si se está editando un plan anterior.

    Retorna
    -------
    str  Mensaje en Markdown.
    """
    nombres_dias = list(dias.keys())
    paradas = sum(len(actividades) for actividades in dias.values())

    plural_dia    = "s" if len(nombres_dias) != 1 else ""
    plural_parada = "s" if paradas != 1 else ""
    detalle = (
        f"**{len(nombres_dias)} día{plural_dia}** ({', '.join(nombres_dias)}) "
        f"con {paradas} parada{plural_parada}"
    )

    if actualizado:
        return (
            f"✅ He actualizado tu itinerario por **{destino}** con los cambios "
            f"solicitados. El plan cubre {detalle}."
        )

    return (
        f"✅ He generado tu itinerario por **{destino}** para {detalle}. "
        f"¡Espero que disfrutes la visita! Puedes pedirme cambios cuando quieras."
    )


def _linea_desplazamiento(distancia_km, con_cuesta=False):
    """
    Describe el desplazamiento hasta la siguiente parada.

    La distancia es geodésica —línea recta entre coordenadas, sin calles ni
    pendientes—, así que el texto lo dice en lugar de prometer un trayecto
    que no se ha calculado. Los tramos que salvan el desnivel del cerro de
    Santa Catalina se marcan aparte: ahí el tiempo a pie no significa nada.
    """
    minutos_estimados = int(distancia_km / _VELOCIDAD_PASO_KM_MIN)

    if con_cuesta:
        return (
            f"*🚗 Desplazamiento: {round(distancia_km, 1)} km en línea recta "
            f"hasta el siguiente punto. Se sube al cerro de Santa Catalina, "
            f"con fuerte desnivel: mejor en coche.*"
        )

    if distancia_km < 1.0:
        metros = int(round(distancia_km * 1000))
        return (
            f"*🚶 Desplazamiento: {metros} metros en línea recta hasta el "
            f"siguiente punto (aprox. {minutos_estimados} min a pie)*"
        )

    kms = round(distancia_km, 1)
    return (
        f"*🚗 Desplazamiento: {kms} km en línea recta hasta el siguiente "
        f"punto (aprox. {minutos_estimados} min en coche)*"
    )


def _bloque_actividad(actividad):
    tipo      = actividad.get("tipo", "lugar")
    emoji     = _TIPO_EMOJI.get(tipo, "📍")
    etiqueta  = _TIPO_ETIQUETA.get(tipo, "Actividad")
    hora      = actividad.get("hora", "Sin hora")
    nombre    = actividad.get("nombre", "Sin nombre")
    descripcion = actividad.get("descripcion", "")
    advertencia = actividad.get("advertencia", False)
    mensaje_horario = actividad.get("mensaje_horario", "")

    lineas: list[str] = []

    lineas.append(f"### {emoji} {etiqueta}")

    lineas.append(f"**🕐 {hora}** — {nombre}")

    if descripcion:
        lineas.append(f"> {descripcion}")

    if mensaje_horario and not advertencia:
        lineas.append(f"*✅ {mensaje_horario}*")

    if advertencia and mensaje_horario:
        lineas.append(f"> ⚠️ **Nota del guía:** {mensaje_horario}")
    elif advertencia:
        lineas.append(
            "> ⚠️ **Nota del guía:** El horario de este lugar es ambiguo o no "
            "está disponible. Se recomienda verificar antes de ir o visitar sitios web oficiales."
        )

    return "\n".join(lineas)


def formatear_itinerario_a_markdown(itinerario_dict):
    destino = itinerario_dict.get("destino", "Destino desconocido")
    dias    = itinerario_dict.get("dias", {})

    secciones: list[str] = []

    secciones.append(f"# 🗺️  ITINERARIO — {destino.upper()}")
    secciones.append("---")

    for nombre_dia, actividades in dias.items():
        secciones.append(f"## 📅 ITINERARIO: {nombre_dia.upper()}")
        secciones.append("")

        for i, actividad in enumerate(actividades):
            distancia = actividad.get("distancia_desde_anterior_km", 0.0)
            if i > 0 and distancia > 0.0:
                secciones.append(_linea_desplazamiento(
                    distancia, bool(actividad.get("tramo_con_cuesta"))
                ))
                secciones.append("")

            # Igual que en el panel: los ratos sin nada programado se nombran,
            # para que el salto de horas no parezca un olvido del plan.
            if i > 0:
                libres = minutos_libres(actividades[i - 1], actividad, distancia)
                if libres:
                    secciones.append(f"*⏳ {texto_tiempo_libre(libres)}*")
                    secciones.append("")

            secciones.append(_bloque_actividad(actividad))
            secciones.append("")

        secciones.append("---")

    return "\n".join(secciones)