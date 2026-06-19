import re
from datetime import datetime

_DIAS_ES = ["lunes", "martes", "miércoles", "miercoles", "jueves", "viernes", "sábado", "sabado", "domingo"]
_INDICADORES_CERRADO = ["cerrado", "no abre", "festivo", "cerrada"]
_INDICADORES_AMBIGUO = ["no disponible", "sin horario", "consultar", "variable", "según temporada", "segun temporada", "invierno", "verano"]


_PATRON_RANGO_HORA = re.compile(r"(\d{1,2}:\d{2})\s*(?:a|hasta|-|–|—)\s*(\d{1,2}:\d{2})")


def parsear_duracion_a_minutos(texto_duracion):
    if not texto_duracion:
        return 60  # Si no hay dato, asumimos 1 hora por defecto
        
    texto = texto_duracion.lower().strip()
    
    # Contiene "hora y media"
    if "hora" in texto and "media" in texto:
        match = re.search(r"(\d+)\s*hora", texto)
        horas = int(match.group(1)) if match else 1
        return (horas * 60) + 30
        
    # Contiene solo "hora" u "horas"
    elif "hora" in texto:
        match = re.search(r"(\d+)\s*hora", texto)
        horas = int(match.group(1)) if match else 1
        return horas * 60
        
    # Contiene "minuto" o "minutos" o "m"
    elif "min" in texto or "m" in texto:
        match = re.search(r"(\d+)", texto)
        return int(match.group(1)) if match else 30

    match = re.search(r"(\d+)", texto)
    return int(match.group(1)) if match else 60


# Validar si da tiempo a hacer una actividad
def validar_duracion_actividad(hora_inicio, hora_fin, duracion_estimada):
    FMT = "%H:%M"

    # Traducimos a minutos enteros
    if isinstance(duracion_estimada, str):
        duracion_estimada_minutos = parsear_duracion_a_minutos(duracion_estimada)
    else:
        duracion_estimada_minutos = duracion_estimada


    try:
        t_inicio = datetime.strptime(hora_inicio, FMT)
        t_fin    = datetime.strptime(hora_fin,    FMT)
    except ValueError as exc:
        return {
            "valido":              False,
            "minutos_disponibles": 0,
            "minutos_necesarios":  duracion_estimada_minutos,
            "minutos_faltantes":   duracion_estimada_minutos,
            "mensaje":             f"Formato de hora inválido: {exc}",
        }

    diferencia_minutos = int((t_fin - t_inicio).total_seconds() / 60)

    if diferencia_minutos < 0:
        return {
            "valido":              False,
            "minutos_disponibles": diferencia_minutos,
            "minutos_necesarios":  duracion_estimada_minutos,
            "minutos_faltantes":   duracion_estimada_minutos,
            "mensaje":             f"La hora de fin ({hora_fin}) es anterior a la de inicio ({hora_inicio}). Revisa el rango propuesto.",
        }

    if diferencia_minutos < duracion_estimada_minutos:
        faltantes = duracion_estimada_minutos - diferencia_minutos
        return {
            "valido":              False,
            "minutos_disponibles": diferencia_minutos,
            "minutos_necesarios":  duracion_estimada_minutos,
            "minutos_faltantes":   faltantes,
            "mensaje":             f"Hueco insuficiente: hay {diferencia_minutos} min disponibles pero la visita requiere {duracion_estimada_minutos} min (faltan {faltantes} min).",
        }

    return {
        "valido":              True,
        "minutos_disponibles": diferencia_minutos,
        "minutos_necesarios":  duracion_estimada_minutos,
        "minutos_faltantes":   0,
        "mensaje":             f"Tiempo suficiente: {diferencia_minutos} min disponibles para una visita de {duracion_estimada_minutos} min.",
    }


# Verificar la apertura del lugar propuesto
def verificar_apertura(dia_semana, hora_propuesta, texto_horario):
    texto = texto_horario.lower().strip()
    dia = dia_semana.lower().strip()

    # Apertura ambigua
    if not texto or any(ind in texto for ind in _INDICADORES_AMBIGUO):
        return {
            "disponible": True,
            "mensaje": "Horario no disponible o ambiguo en la base de datos. Se asume apertura con advertencia.",
            "advertencia": True,
        }

    try:
        t_propuesta = datetime.strptime(hora_propuesta, "%H:%M").time()
    except ValueError:
        return {
            "disponible": True,
            "mensaje": f"Formato de hora inválido ('{hora_propuesta}'). Se permite el paso.",
            "advertencia": True,
        }

    # Lugar cerrado según el texto
    for frase in texto.split('.'):
        if dia in frase:
            if any(indicador in frase for indicador in _INDICADORES_CERRADO):
                return {
                    "disponible":  False,
                    "mensaje":     f"El lugar aparece como cerrado los {dia.capitalize()} según el horario registrado.",
                    "advertencia": False,
                }

    # Aislar la frase de la que habla nuestro dia propuesto
    lineas_interes = []
    
    for linea in texto.split('.'):
        if dia in linea:
            lineas_interes.append(linea)
            continue
            
        # Se busca si aparece de la forma "x hasta y"
        match_rango = re.search(r"\b(" + "|".join(_DIAS_ES) + r")\b\s*(?:a|hasta|-|–|—)\s*\b(" + "|".join(_DIAS_ES) + r")\b", linea)
        
        if match_rango:
            dia_inicio_str = match_rango.group(1)
            dia_fin_str = match_rango.group(2)
            
            # Buscamos la posición numérica de esos días en nuestra lista
            idx_inicio = _DIAS_ES.index(dia_inicio_str)
            idx_fin = _DIAS_ES.index(dia_fin_str)
            idx_actual = _DIAS_ES.index(dia)
            
            # Normalizamos los índices por si mapean días con tilde (miércoles=2, miercoles=3)
            mapeo_real = {0:0, 1:1, 2:2, 3:2, 4:4, 5:5, 6:6, 7:6, 8:8}
            
            idx_inicio_real = mapeo_real[idx_inicio]
            idx_fin_real = mapeo_real[idx_fin]
            idx_actual_real = mapeo_real[idx_actual]
            
            # Si el día actual cae dentro del rango (ej: martes (1) está entre lunes (0) y viernes (4))
            if idx_inicio_real <= idx_actual_real <= idx_fin_real:
                lineas_interes.append(linea)
                
    # Si no encontramos ninguna frase específica del día, analizamos todo el texto
    texto_analizar = " ".join(lineas_interes) if lineas_interes else texto

    # Extraer rangos de la sección de interés
    matches = _PATRON_RANGO_HORA.findall(texto_analizar)

    if matches:
        rangos_str = []
        for apertura_str, cierre_str in matches:
            try:
                t_apertura = datetime.strptime(apertura_str, "%H:%M").time()
                t_cierre = datetime.strptime(cierre_str, "%H:%M").time()
            except ValueError:
                continue

            rangos_str.append(f"{apertura_str}–{cierre_str}")

            if t_apertura <= t_propuesta <= t_cierre:
                return {
                    "disponible": True,
                    "mensaje": f"Confirmado: hora ({hora_propuesta}) dentro del rango {apertura_str}-{cierre_str}.",
                    "advertencia": False,
                }

        return {
            "disponible": False,
            "mensaje": f"Fuera de horario para el {dia.capitalize()}. Rangos detectados: {', '.join(rangos_str)}.",
            "advertencia": False,
        }

    # Si hay texto pero no se pudieron obtener rangos numéricos exactos
    return {
        "disponible": True,
        "mensaje": "Horario descriptivo textual. Se asume abierto bajo advertencia para el agente.",
        "advertencia": True,
    }