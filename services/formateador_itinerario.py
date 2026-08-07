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


def _linea_desplazamiento(distancia_km):
    minutos_estimados = int(distancia_km / _VELOCIDAD_PASO_KM_MIN)

    if distancia_km < 1.0:
        metros = int(round(distancia_km * 1000))
        return (
            f"*🚶 Desplazamiento: {metros} metros hasta el siguiente punto "
            f"(aprox. {minutos_estimados} min a pie)*"
        )
    else:
        kms = round(distancia_km, 1)
        return (
            f"*🚗 Desplazamiento: {kms} km hasta el siguiente punto "
            f"(aprox. {minutos_estimados} min en coche)*"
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
                secciones.append(_linea_desplazamiento(distancia))
                secciones.append("")

            secciones.append(_bloque_actividad(actividad))
            secciones.append("")

        secciones.append("---")

    return "\n".join(secciones)