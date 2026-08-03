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

Necesita ChromaDB en local (para el mapa de coordenadas), pero NO el servidor
de modelos: no se llama al LLM en ningún momento.

Ejecutar desde la raíz del proyecto:
    python test_validador_itinerario.py
"""

import os
import sys

os.environ["PYTHONUTF8"] = "1"
sys.stdout.reconfigure(encoding="utf-8")

from langchain_core.messages import HumanMessage

from agents.validator_agent import _entidades_rechazadas, agente_validador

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

    print("\n" + "=" * ANCHO)
    if fallos:
        print(f"  {fallos} comprobación(es) FALLIDA(s).")
        print("=" * ANCHO)
        sys.exit(1)

    print("  Todas las invariantes del validador se cumplen.")
    print("=" * ANCHO)


if __name__ == "__main__":
    main()
