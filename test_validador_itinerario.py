"""
test_validador_itinerario.py
============================
Pruebas del nodo validador (agents/validator_agent.py).

El planificador funciona con un modelo de 8B que ignora las reglas de
composición del prompt por muchas veces que se le repitan. El validador las
impone después con reglas exactas, así que estas pruebas comprueban las
invariantes que debe garantizar, partiendo de itinerarios defectuosos REALES
observados en ejecución:

  1. COMPOSICIÓN     : como mucho dos comidas en franja española, más visitas
                       que comidas, un solo hotel y siempre como cierre del día.
  2. TIPOS           : un restaurante etiquetado como 'lugar' se corrige desde
                       los metadatos (si no, el contador de comidas no lo ve).
  3. ALOJAMIENTO     : el mismo hotel todas las noches, no uno distinto cada día.
  4. VENTANA DEL VIAJE: "llego el viernes por la tarde y me voy el domingo por
                       la tarde" recorta el primer y el último día. Sin
                       indicaciones, el plan debe quedar EXACTAMENTE igual que
                       antes: es la comprobación de no regresión.
  5. PARADAS RECHAZADAS: lo que el turista descarta por su nombre no se repone
                       al rellenar los días, pero "añade X" sigue funcionando.
  6. REORDENACIÓN POR RUTA: las visitas se reordenan para acortar el camino
                       a pie, pero el recorrido NUNCA puede salir más largo
                       que el original, y los anclajes (comidas en franja,
                       alojamiento al cierre) no se mueven.
  7. MISMO SITIO, VARIOS NOMBRES: "Catedral de la Asunción" y "Pasear por la
                       Plaza de Santa María" están indexadas en las mismas
                       coordenadas y salían como dos paradas separadas.
  8. DURACIÓN POR PARADA: cada visita ocupa lo que de verdad lleva (media
                       hora en San Bartolomé, dos en el Castillo) en vez de
                       la hora y media fija que se reservaba a todas, que
                       dejaba huecos muertos detrás de las visitas cortas.
  9. CUESTA DEL CERRO: los tramos que suben o bajan de Santa Catalina se
                       marcan, porque la distancia en línea recta los
                       describe como un paseo de once minutos.
 10. HORAS DEL RELOJ DE 12: "nos vamos a las 8 de la tarde" se leía como
                       las 08:00, la ventana del viaje quedaba invertida y
                       el turista recibía un itinerario COMPLETAMENTE VACÍO.

Necesita ChromaDB en local (para los mapas de coordenadas y de duraciones),
pero NO el servidor de modelos: no se llama al LLM en ningún momento.

Ejecutar desde la raíz del proyecto:
    python test_validador_itinerario.py
"""

import os
import sys

os.environ["PYTHONUTF8"] = "1"
sys.stdout.reconfigure(encoding="utf-8")

from langchain_core.messages import AIMessage, HumanMessage

from agents.validator_agent import (
    _a_minutos,
    _detectar_llegada_y_salida,
    _entidades_rechazadas,
    _recalcular_distancias,
    _reconstruir_dia,
    agente_validador,
)
from agents.conversational_agent import agente_conversacional
from services.edicion_itinerario import (
    nombres_del_plan,
    parada_rechazada,
    quitar_parada,
)
from services.motor_busqueda_geo import (
    construir_mapa_coordenadas,
    construir_mapa_duraciones,
)

ANCHO = 72


def parada(hora: str, tipo: str, nombre: str) -> dict:
    """Construye una actividad con los campos que espera el formateador."""
    return {
        "hora": hora, "tipo": tipo, "nombre": nombre, "descripcion": "",
        "distancia_desde_anterior_km": 0.0,
        "advertencia": False, "mensaje_horario": "",
    }


def dia_completo(sufijo: str) -> list[dict]:
    """Un día bien formado: 4 visitas, almuerzo, cena y hotel."""
    return [
        parada("09:00 - 10:30", "lugar",       f"Lugar {sufijo}A"),
        parada("11:00 - 12:30", "lugar",       f"Lugar {sufijo}B"),
        parada("14:00 - 15:30", "restaurante", f"Resto {sufijo}A"),
        parada("16:00 - 17:30", "lugar",       f"Lugar {sufijo}C"),
        parada("18:00 - 19:30", "lugar",       f"Lugar {sufijo}D"),
        parada("21:00 - 22:30", "restaurante", f"Resto {sufijo}B"),
        parada("23:00 - 00:00", "hotel",       "Hotel Fijo"),
    ]


def validar(dias: dict, mensaje: str, candidatos: list[dict] | None = None) -> dict:
    """Ejecuta el nodo validador y devuelve los días corregidos."""
    resultado = agente_validador({
        "itinerario_actual":     {"destino": "Jaén", "dias": dias},
        "contexto_recuperado":   [],
        "candidatos_itinerario": candidatos or [],
        "messages":              [HumanMessage(content=mensaje)],
    })
    return resultado["itinerario_actual"]["dias"]


def resumir(dias: dict) -> None:
    for nombre_dia, actividades in dias.items():
        linea = " | ".join(f"{a['hora'][:5]} {a['tipo'][:4]}" for a in actividades)
        print(f"    {nombre_dia:10s}: {linea}")


def _minutos_de_franja(hora: str) -> int:
    """Minutos que dura una franja "HH:MM - HH:MM"."""
    inicio, fin = (_a_minutos(p) for p in hora.split(" - "))
    return (fin - inicio) % (24 * 60)


def comprobar(condicion: bool, descripcion: str) -> int:
    print(f"  {'✓' if condicion else '✗'}  {descripcion}")
    return 0 if condicion else 1


def main() -> None:
    print("\n" + "=" * ANCHO)
    print("  Validador de itinerarios — invariantes de composición")
    print("=" * ANCHO)
    fallos = 0

    # -- 1. Sin indicaciones: el plan no debe cambiar ------------------------
    print(f"\n{'─' * ANCHO}\n  1. Sin indicaciones horarias (NO REGRESIÓN)\n{'─' * ANCHO}")
    dias = validar({d: dia_completo(d[0]) for d in ("Viernes", "Sábado", "Domingo")},
                   "Organízame un fin de semana en Jaén")
    resumir(dias)
    primero = list(dias.values())[0]
    fallos += comprobar(primero[0]["hora"].startswith("09:00"), "el día empieza a las 09:00")
    fallos += comprobar(sum(1 for a in primero if a["tipo"] == "lugar") == 4, "quedan 4 visitas")
    fallos += comprobar(sum(1 for a in primero if a["tipo"] == "restaurante") == 2, "quedan almuerzo y cena")
    fallos += comprobar(any(a["hora"].startswith("21:00") for a in primero), "la cena sigue a las 21:00")
    fallos += comprobar(primero[-1]["tipo"] == "hotel", "el hotel cierra el día")

    # -- 2. Ventana del viaje ------------------------------------------------
    print(f"\n{'─' * ANCHO}\n  2. Llegada y salida indicadas por el turista\n{'─' * ANCHO}")
    dias = validar({d: dia_completo(d[0]) for d in ("Viernes", "Sábado", "Domingo")},
                   "Llego el viernes por la tarde y me voy el domingo por la tarde")
    resumir(dias)
    jornadas = list(dias.values())
    fallos += comprobar(jornadas[0][0]["hora"] >= "16:00", "el viernes no empieza antes de las 16:00")
    fallos += comprobar(jornadas[1][0]["hora"].startswith("09:00"), "el sábado no se toca")
    fallos += comprobar(jornadas[-1][-1]["tipo"] != "hotel", "el domingo no lleva alojamiento")
    fallos += comprobar(
        not any(a["tipo"] == "restaurante" and a["hora"].startswith("21:00") for a in jornadas[-1]),
        "el domingo no lleva cena",
    )

    # -- 3. Tipos mal etiquetados y alojamiento repetido ---------------------
    print(f"\n{'─' * ANCHO}\n  3. Tipo incorrecto y un hotel distinto cada noche\n{'─' * ANCHO}")
    candidatos = [
        {"nombre": "La Cruz Chica",             "tipo": "restaurante", "texto": "Restaurante."},
        {"nombre": "Grazie Mille",              "tipo": "restaurante", "texto": "Italiano."},
        {"nombre": "Mercado de San Francisco",  "tipo": "lugar",       "texto": "Mercado."},
        {"nombre": "Plaza del Pósito",          "tipo": "lugar",       "texto": "Plaza."},
        {"nombre": "Basílica de San Ildefonso", "tipo": "lugar",       "texto": "Templo."},
        {"nombre": "Hotel Xauen",               "tipo": "hotel",       "texto": "Hotel."},
    ]
    dias = validar(
        {
            # 'La Cruz Chica' es un restaurante, pero llega como 'lugar'
            "Viernes": [parada("09:00 - 10:30", "lugar", "Palacio Provincial de Jaén"),
                        parada("11:00 - 12:30", "lugar", "La Cruz Chica"),
                        parada("23:00 - 00:00", "hotel", "Hotel Xauen")],
            "Sábado":  [parada("09:00 - 10:30", "lugar", "Plaza del Pósito"),
                        parada("23:00 - 00:00", "hotel", "Apartamentos La Catedral De Jaen")],
        },
        "Organízame dos días en Jaén y recomiéndame también hoteles",
        candidatos,
    )
    resumir(dias)
    hoteles = {a["nombre"] for acts in dias.values() for a in acts if a["tipo"] == "hotel"}
    fallos += comprobar(len(hoteles) == 1, f"un único alojamiento en todo el viaje ({hoteles})")
    for nombre_dia, actividades in dias.items():
        visitas = sum(1 for a in actividades if a["tipo"] == "lugar")
        comidas = sum(1 for a in actividades if a["tipo"] == "restaurante")
        fallos += comprobar(comidas <= 2 and visitas > comidas,
                            f"{nombre_dia}: {visitas} visitas y {comidas} comidas")

    # -- 4. Paradas rechazadas ----------------------------------------------
    print(f"\n{'─' * ANCHO}\n  4. Paradas que el turista rechaza por su nombre\n{'─' * ANCHO}")
    casos_rechazo = [
        ("No me convence el mercado de san francisco. Modifícalo por otra cosa",
         {"mercado san francisco"}),
        ("Quita el Mercado de San Francisco",                    {"mercado san francisco"}),
        ("Cambia la Plaza del Pósito por otra cosa",             {"plaza posito"}),
        # "cambia X POR Y": se rechaza X, pero Y es lo que pide
        ("Cambia el Mercado de San Francisco por la Plaza del Pósito",
         {"mercado san francisco"}),
        # Nombrar un sitio sin rechazarlo no debe excluirlo
        ("Añade el Mercado de San Francisco",                    set()),
        ("Quiero ir al Mercado de San Francisco",                set()),
        ("Organízame un fin de semana en Jaén",                  set()),
    ]
    for mensaje, esperado in casos_rechazo:
        obtenido = _entidades_rechazadas([HumanMessage(content=mensaje)], candidatos)
        fallos += comprobar(obtenido == esperado,
                            f"{sorted(obtenido)!s:28s} <- {mensaje[:46]!r}")

    # -- 6. Navegación indexada: el recorrido no puede empeorar -------------
    print(f"\n{'─' * ANCHO}\n  6. Reordenación por ruta\n{'─' * ANCHO}")

    mapa = construir_mapa_coordenadas()
    if not mapa:
        print("  ⚠  ChromaDB no disponible: bloque omitido.")
    else:
        # Cuatro monumentos reales del centro, en un orden que zigzaguea a
        # propósito: el Castillo está en el cerro y los otros tres abajo.
        visitas = [
            parada("09:00 - 10:30", "lugar", "Castillo de Santa Catalina"),
            parada("11:00 - 12:30", "lugar", "Baños Árabes"),
            parada("16:00 - 17:30", "lugar", "Mirador de la Cruz"),
            parada("18:00 - 19:30", "lugar", "Basílica de San Ildefonso"),
        ]
        dia = visitas + [
            parada("14:00 - 15:30", "restaurante", "Bagá"),
            parada("21:00 - 22:30", "restaurante", "Yakibérico"),
            parada("23:00 - 00:00", "hotel",       "Hotel Xauen"),
        ]

        sin_ruta,  _ = _reconstruir_dia(list(dia), mapa=None)
        con_ruta,  _ = _reconstruir_dia(list(dia), mapa=mapa)

        _recalcular_distancias({"lunes": sin_ruta},  mapa)
        _recalcular_distancias({"lunes": con_ruta},  mapa)

        km = lambda paradas: sum(p["distancia_desde_anterior_km"] for p in paradas)
        km_sin, km_con = km(sin_ruta), km(con_ruta)
        print(f"    recorrido sin reordenar: {km_sin:.2f} km")
        print(f"    recorrido reordenado:    {km_con:.2f} km")

        # La invariante que de verdad importa: NUNCA puede salir peor, porque
        # el orden original está entre las permutaciones que se evalúan.
        fallos += comprobar(km_con <= km_sin + 1e-9,
                            "el recorrido reordenado no es más largo que el original")

        # Los anclajes no se mueven: comidas en franja y hotel al cierre.
        horas_comidas = [p["hora"][:5] for p in con_ruta if p["tipo"] == "restaurante"]
        fallos += comprobar(sorted(horas_comidas) == ["14:00", "21:00"],
                            "las comidas siguen en franja española")
        fallos += comprobar(con_ruta[-1]["tipo"] == "hotel",
                            "el alojamiento sigue cerrando el día")
        fallos += comprobar(
            {p["nombre"] for p in con_ruta} == {p["nombre"] for p in sin_ruta},
            "no se añade ni se pierde ninguna parada al reordenar")

    # -- 7. Un mismo sitio con varios nombres -------------------------------
    print(f"\n{'─' * ANCHO}\n  7. Deduplicación por posición\n{'─' * ANCHO}")

    if not construir_mapa_coordenadas():
        print("  ⚠  ChromaDB no disponible: bloque omitido.")
    else:
        # Nombres DISTINTOS indexados en coordenadas idénticas o casi. Sin la
        # deduplicación por posición el plan mandaba a las dos como paradas
        # separadas de hora y media, a cero metros una de otra.
        dias = validar(
            {"Sábado": [
                parada("09:00 - 10:30", "lugar", "Catedral de la Asunción"),
                parada("11:00 - 12:30", "lugar", "Pasear por la Plaza de Santa María"),
                parada("14:00 - 15:30", "restaurante", "Bagá"),
                parada("16:00 - 17:30", "lugar", "Basílica de San Ildefonso"),
                parada("18:00 - 19:30", "lugar", "Iglesia y plaza San Ildefonso"),
                parada("19:00 - 20:30", "lugar", "Baños Árabes"),
                parada("20:00 - 21:00", "lugar", "Palacio de Villardompardo"),
                parada("21:00 - 22:30", "restaurante", "Yakibérico"),
                parada("23:00 - 00:00", "hotel", "Hotel Xauen"),
            ]},
            "Organízame el sábado en Jaén",
        )
        resumir(dias)
        nombres = {a["nombre"] for a in dias["Sábado"]}

        for uno, otro in (
            ("Catedral de la Asunción",   "Pasear por la Plaza de Santa María"),
            ("Basílica de San Ildefonso", "Iglesia y plaza San Ildefonso"),
            ("Baños Árabes",              "Palacio de Villardompardo"),
        ):
            fallos += comprobar(not {uno, otro} <= nombres,
                                f"no coexisten «{uno[:26]}» y «{otro[:26]}»")

        # El monumento NO debe caerse por tener un restaurante a 37 metros:
        # la comparación de posición es solo entre paradas del mismo tipo.
        fallos += comprobar("Basílica de San Ildefonso" in nombres,
                            "San Ildefonso sobrevive pese al Bagá a 37 m")
        fallos += comprobar("Bagá" in nombres,
                            "el restaurante vecino también se conserva")

        # Y NO se aplica a los restaurantes. En el centro están pegados unos a
        # otros (La Espuela a 15 m de La Maestra, Plaza Vieja a 18 m de
        # Gastrobar Al Cielo), así que filtrarlos por posición dejaba sin
        # comidas los últimos días del plan.
        dias = validar(
            {
                "Viernes": [parada("09:00 - 10:30", "lugar", "Catedral de la Asunción"),
                            parada("14:00 - 15:30", "restaurante", "La Maestra")],
                "Sábado":  [parada("09:00 - 10:30", "lugar", "Refugio antiaéreo de Jaén")],
                "Domingo": [parada("09:00 - 10:30", "lugar", "Mirador de la Cruz")],
            },
            "Organízame un fin de semana en Jaén",
            [{"nombre": n, "tipo": "lugar", "texto": n + "."} for n in (
                "Mercado de San Francisco", "Plaza del Pósito", "Iglesia de San Juan",
                "Basílica de San Ildefonso", "Iglesia de San Bartolomé",
                "Real Convento de Santo Domingo", "Museo de Jaén",
                "Palacio Provincial de Jaén", "Puerta del Ángel",
            )] + [{"nombre": n, "tipo": "restaurante", "texto": n + "."} for n in (
                "La Maestra", "Grazie Mille", "Gastrobar Al Cielo", "La Cruz Chica",
                "Los Barriles", "La Espuela",
            )],
        )
        for nombre_dia, actividades in dias.items():
            comidas = sum(1 for a in actividades if a["tipo"] == "restaurante")
            fallos += comprobar(comidas == 2,
                                f"{nombre_dia} conserva almuerzo y cena ({comidas})")

    # -- 8. Duración real de cada visita ------------------------------------
    print(f"\n{'─' * ANCHO}\n  8. Duración por parada\n{'─' * ANCHO}")

    if not construir_mapa_duraciones():
        print("  ⚠  ChromaDB no disponible: bloque omitido.")
    else:
        dias = validar(
            {"Sábado": [
                parada("09:00 - 10:30", "lugar", "Iglesia de San Bartolomé"),
                parada("11:00 - 12:30", "lugar", "Plaza Deán Mazas"),
                parada("12:00 - 13:30", "lugar", "Castillo de Santa Catalina"),
                parada("14:00 - 15:30", "restaurante", "Bagá"),
                parada("16:00 - 17:30", "lugar", "Convento de Santa Teresa"),
                parada("21:00 - 22:30", "restaurante", "Yakibérico"),
                parada("23:00 - 00:00", "hotel", "Hotel Xauen"),
            ]},
            "Organízame el sábado en Jaén",
        )
        minutos = {a["nombre"]: _minutos_de_franja(a["hora"]) for a in dias["Sábado"]}
        for nombre, esperado, motivo in (
            ("Castillo de Santa Catalina", 120, "dato real: 2 horas"),
            ("Iglesia de San Bartolomé",    30, "dato real: 30 minutos"),
            ("Convento de Santa Teresa",    15, "dato real: 15 minutos"),
            ("Plaza Deán Mazas",            20, "sin dato: espacio abierto"),
        ):
            fallos += comprobar(minutos.get(nombre) == esperado,
                                f"{nombre[:30]:30s} {minutos.get(nombre)} min  ({motivo})")

        # Sin solapes: cada parada empieza después de que acabe la anterior.
        horas = sorted(
            (_a_minutos(a["hora"]), _minutos_de_franja(a["hora"]))
            for a in dias["Sábado"] if a["tipo"] != "hotel"
        )
        sin_solapes = all(
            inicio >= horas[i - 1][0] + horas[i - 1][1]
            for i, (inicio, _) in enumerate(horas) if i
        )
        fallos += comprobar(sin_solapes, "ninguna parada solapa con la anterior")

    # -- 9. Tramos que salvan el desnivel del cerro -------------------------
    print(f"\n{'─' * ANCHO}\n  9. Cuesta del cerro de Santa Catalina\n{'─' * ANCHO}")

    mapa = construir_mapa_coordenadas()
    if not mapa:
        print("  ⚠  ChromaDB no disponible: bloque omitido.")
    else:
        dia = [
            parada("09:00 - 10:30", "lugar", "Catedral de la Asunción"),
            parada("11:00 - 13:00", "lugar", "Castillo de Santa Catalina"),
            parada("13:30 - 13:50", "lugar", "Mirador de la Cruz"),
            parada("16:00 - 16:30", "lugar", "Iglesia de San Juan"),
        ]
        _recalcular_distancias({"Domingo": dia}, mapa)
        cuesta = {a["nombre"]: a.get("tramo_con_cuesta") for a in dia}

        # 876 m en línea recta pero 200 de desnivel: no son 11 min andando.
        fallos += comprobar(cuesta["Castillo de Santa Catalina"] is True,
                            "Catedral → Castillo se marca como cuesta")
        fallos += comprobar(cuesta["Iglesia de San Juan"] is True,
                            "Mirador → San Juan se marca como cuesta")
        # Dentro del propio cerro sí se anda: 202 m entre castillo y mirador.
        fallos += comprobar(cuesta["Mirador de la Cruz"] is False,
                            "Castillo → Mirador NO se marca (202 m, en llano)")

    # -- 10. Horas del reloj de 12 y ventanas incoherentes ------------------
    print(f"\n{'─' * ANCHO}\n  10. \"A las 8 de la tarde\"\n{'─' * ANCHO}")

    # El caso real que devolvía un itinerario COMPLETAMENTE VACÍO: la salida se
    # leía como las 08:00, la ventana quedaba invertida y no había ni un tramo
    # donde colocar una visita.
    casos_hora: list[tuple[str, int | None, int | None]] = [
        ("Llegamos a las 10 de la mañana y nos vamos a las 8 de la tarde",
         10 * 60, 20 * 60),
        ("Llego a las 9 de la noche",           21 * 60, None),
        ("Llego a las 8 de la mañana",           8 * 60, None),
        ("Llego a las 16:30 y me voy a las 20:00", 16 * 60 + 30, 20 * 60),
        # Sin número sigue funcionando la tabla de franjas, como antes.
        ("Llego el viernes por la tarde y me voy el domingo por la tarde",
         16 * 60, 18 * 60),
        ("Organízame un fin de semana en Jaén",  None, None),
    ]
    for mensaje, esperado_llegada, esperado_salida in casos_hora:
        llegada, salida = _detectar_llegada_y_salida([HumanMessage(content=mensaje)])
        correcto = llegada == esperado_llegada and salida == esperado_salida
        fallos += comprobar(correcto, f"{str(llegada):>5} → {str(salida):>5}  {mensaje[:42]!r}")

    dias = validar(
        {"Sábado": [parada("10:00 - 11:30", "lugar", "Catedral de la Asunción")]},
        "Organízame un sábado en Jaén. Llegamos a las 10 de la mañana "
        "y nos vamos a las 8 de la tarde",
        [{"nombre": n, "tipo": "lugar", "texto": n + "."} for n in (
            "Mercado de San Francisco", "Palacio del Condestable Iranzo",
            "Palacio Provincial de Jaén", "Plaza del Pósito",
        )] + [{"nombre": n, "tipo": "restaurante", "texto": n + "."} for n in (
            "La Cruz Chica", "Los Barriles",
        )],
    )
    resumir(dias)
    paradas_sabado = dias["Sábado"]
    fallos += comprobar(len(paradas_sabado) > 0,
                        f"el plan NO sale vacío ({len(paradas_sabado)} paradas)")
    fallos += comprobar(
        all(_a_minutos(a["hora"]) >= 10 * 60 for a in paradas_sabado),
        "ninguna parada empieza antes de la llegada")
    fallos += comprobar(
        not any(a["hora"].startswith("21:00") for a in paradas_sabado),
        "no hay cena: a las 21:00 el turista ya se ha ido")

    # -- 11. La franja pegada al día, sin verbo de llegada -------------------
    print(f"\n{'─' * ANCHO}\n  11. \"Para viernes por la tarde y sábado completo\"\n{'─' * ANCHO}")

    # El turista no dice "llego": dice "para viernes por la tarde". La
    # restricción se perdía entera y el viernes arrancaba a las 09:00.
    casos_franja: list[tuple[str, int | None]] = [
        ("Organízame un itinerario para viernes por la tarde y sábado completo", 16 * 60),
        ("Plan para el sábado por la mañana",                                     9 * 60),
        # Del último día se ocupa el tramo de los verbos, no este.
        ("Organízame el sábado completo y el domingo por la mañana",             None),
        ("Organízame un fin de semana en Jaén",                                  None),
    ]
    for mensaje, esperado in casos_franja:
        llegada, _ = _detectar_llegada_y_salida([HumanMessage(content=mensaje)])
        fallos += comprobar(llegada == esperado,
                            f"llegada={str(llegada):>5}  {mensaje[:46]!r}")

    dias = validar(
        {"Viernes": [parada("09:00 - 10:30", "lugar", "Plaza del Pósito")],
         "Sábado":  [parada("09:00 - 10:30", "lugar", "Arco de San Lorenzo")]},
        "Organízame un itinerario para viernes por la tarde y sábado completo",
        [{"nombre": n, "tipo": "lugar", "texto": n + "."} for n in (
            "Palacio Provincial de Jaén", "Iglesia de la Merced",
            "Convento de Santa Teresa", "Mercado de San Francisco",
        )] + [{"nombre": n, "tipo": "restaurante", "texto": n + "."} for n in (
            "La Cruz Chica", "Grazie Mille", "La Maestra",
        )],
    )
    resumir(dias)
    fallos += comprobar(list(dias.keys()) == ["Viernes", "Sábado"],
                        f"el plan tiene los dos días ({list(dias.keys())})")
    fallos += comprobar(
        all(_a_minutos(a["hora"]) >= 16 * 60 for a in dias["Viernes"]),
        "el viernes no empieza antes de las 16:00")
    fallos += comprobar(
        dias["Sábado"][0]["hora"].startswith("09:00"),
        "el sábado sí arranca por la mañana")

    # La ventana del viaje tiene que sobrevivir a los turnos de edición. Solo
    # se miraba el último mensaje, así que al pedir un cambio —que no habla de
    # horas— el viernes volvía a empezar a las 09:00 y el plan pasaba de 10
    # paradas a 16.
    historial_edicion = [
        HumanMessage(content="Organízame dos días en Jaén. "
                             "Llego el viernes a las 6 de la tarde"),
        AIMessage(content="He generado tu itinerario por Jaén para 2 días."),
        HumanMessage(content="Cambia el palacio del condestable Iranzo"),
    ]
    llegada_tras_edicion, _ = _detectar_llegada_y_salida(historial_edicion)
    fallos += comprobar(
        llegada_tras_edicion == 18 * 60,
        f"la llegada de las 18:00 sobrevive al turno de edición "
        f"({llegada_tras_edicion})")

    # La hora se escribe con letra tan a menudo como con dígito, y la franja
    # con "de la tarde" tanto como con "por la tarde". Con solo dígitos y solo
    # "por la", "llego el viernes a las seis de la tarde" no se detectaba.
    casos_hora = [
        ("Llego el viernes a las seis de la tarde",     18 * 60),
        ("Llego el viernes a las 6 de la tarde",        18 * 60),
        ("Llego el viernes a las seis y media de la tarde", 18 * 60 + 30),
        ("Llego el viernes a las 16:30",                16 * 60 + 30),
        ("Llego el viernes por la tarde",               16 * 60),
        ("Llego el viernes de la tarde",                16 * 60),
        ("Llego el viernes a las diez de la manana",    10 * 60),
    ]
    for texto, esperado in casos_hora:
        obtenida, _ = _detectar_llegada_y_salida([HumanMessage(content=texto)])
        fallos += comprobar(obtenida == esperado,
                            f"«{texto[18:]}» → {esperado // 60:02d}:{esperado % 60:02d} "
                            f"(obtenido {obtenida})")

    # ------------------------------------------------------------------
    print(f"\n{'─' * ANCHO}\n  12. Sustituir una parada del plan\n{'─' * ANCHO}")
    # Pedir "cambia La Espuela por otro restaurante" acababa en el agente geo,
    # que respondía con una lista de sitios cercanos y dejaba el plan intacto.
    # El router no podía distinguirlo de una recomendación leyendo solo el
    # texto: lo que las separa es que haya un itinerario abierto.

    plan_ejemplo = {
        "destino": "Jaén",
        "dias": {"Viernes": [
            parada("09:00 - 10:30", "lugar",       "Visitar la Catedral de Jaén"),
            parada("11:00 - 12:30", "lugar",       "Mercado de San Francisco"),
            parada("14:00 - 15:30", "restaurante", "La Espuela"),
            parada("21:00 - 22:30", "restaurante", "La Maestra"),
            parada("23:00 - 00:00", "hotel",       "Hotel Xauen"),
        ]},
    }
    nombres = nombres_del_plan(plan_ejemplo)

    casos_rechazo = [
        ("No quiero comer en la espuela, cambialo por otro restaurante", "La Espuela"),
        ("Cambia La Espuela por otro restaurante",                       "La Espuela"),
        ("No me convence el Mercado de San Francisco, cámbialo",  "Mercado de San Francisco"),
        ("Cambia la Catedral por otro sitio",            "Visitar la Catedral de Jaén"),
        # El sustituto va detrás del 'por' y no debe confundirse con el rechazo.
        ("Cambia La Espuela por La Maestra",                             "La Espuela"),
        # Sin expresión de rechazo no se toca nada.
        ("Añade también el domingo",                                            None),
        ("Recomiéndame un restaurante",                                         None),
        # Dos paradas a la vez: no se adivina cuál quitar.
        ("Quita La Espuela y La Maestra",                                       None),
    ]
    for texto, esperado in casos_rechazo:
        fallos += comprobar(parada_rechazada(texto, nombres) == esperado,
                            f"«{texto[:46]}» → {esperado}")

    sin_espuela = quitar_parada(plan_ejemplo, "La Espuela")
    fallos += comprobar("La Espuela" not in nombres_del_plan(sin_espuela),
                        "quitar_parada retira la parada indicada")
    fallos += comprobar(len(nombres_del_plan(plan_ejemplo)) == 5,
                        "y no modifica el itinerario original")

    # El atajo del router no llega a consultar al modelo, así que este caso se
    # puede comprobar sin servidor.
    intencion = agente_conversacional({
        "messages": [HumanMessage(
            content="No quiero comer en la espuela, cambialo por otro restaurante")],
        "itinerario_actual": plan_ejemplo,
    }).get("intencion_detectada")
    fallos += comprobar(intencion == "planificar_itinerario",
                        f"el router manda la sustitución al planificador ({intencion})")

    print("\n" + "=" * ANCHO)
    if fallos:
        print(f"  {fallos} comprobación(es) FALLIDA(s).")
        print("=" * ANCHO)
        sys.exit(1)

    print("  Todas las invariantes del validador se cumplen.")
    print("=" * ANCHO)


if __name__ == "__main__":
    main()
