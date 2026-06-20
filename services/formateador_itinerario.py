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