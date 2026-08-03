"""
test_geo_agente.py
==================
Pruebas del agente de geo-recomendaciones y de la normalización de entidades.

Cubre los dos fallos que hacían que el asistente inventara hoteles:

  1. DETECCIÓN DE TIPO. Las palabras clave están en singular y la comparación
     era por token exacto, así que "hotel" acertaba y "hoteles" no: la consulta
     caía al tipo por defecto 'lugar', el RAG devolvía monumentos y el modelo,
     sin un solo hotel delante, se los inventaba. Se comprueban plurales,
     expresiones de varias palabras, acentos y, sobre todo, los NEGATIVOS: las
     consultas que deben seguir yendo a 'lugar'.

  2. NORMALIZACIÓN DE NOMBRES. La comprobación de la catedral se hacía con un
     'in', así que colapsaba cualquier entidad que la mencionara y el hotel
     "Apartamentos La Catedral De Jaen" compartía clave con el monumento.

No necesita red ni el servidor de modelos: son funciones puras.

Ejecutar desde la raíz del proyecto:
    python test_geo_agente.py
"""

import os
import sys

os.environ["PYTHONUTF8"] = "1"
sys.stdout.reconfigure(encoding="utf-8")

from agents.geo_agent import _detectar_tipo_entidad
from services.motor_busqueda_geo import normalizar_nombre_entidad

ANCHO = 72


# ---------------------------------------------------------------------------
# Casos
# ---------------------------------------------------------------------------

# (consulta, tipo esperado)
CASOS_TIPO: list[tuple[str, str]] = [
    # Plurales: el fallo original
    ("Que hoteles hay en jaen?",                "hotel"),
    ("Recomiendame otros hoteles distintos",    "hotel"),
    ("Busco alojamientos baratos",              "hotel"),
    ("¿Qué restaurantes hay?",                  "restaurante"),
    ("Dime bares cerca",                        "restaurante"),
    ("cafeterias buenas",                       "restaurante"),
    ("pensiones baratas",                       "hotel"),
    ("apartamentos turisticos",                 "hotel"),
    ("albergues",                               "hotel"),

    # Singular: ya funcionaba, no debe romperse
    ("Recomiéndame un hotel",                   "hotel"),
    ("Recomiéndame un restaurante",             "restaurante"),
    ("¿Dónde puedo dormir?",                    "hotel"),
    ("¿Dónde puedo cenar?",                     "restaurante"),

    # Claves de varias palabras: antes eran entradas muertas
    ("no se donde comer hoy",                   "restaurante"),
    ("dime donde dormir",                       "hotel"),
    ("me gustaria comer algo rico",             "restaurante"),
    ("donde quedarme en Jaen",                  "hotel"),

    # Acentos
    ("una pensión céntrica",                    "hotel"),
    ("cafetería con wifi",                      "restaurante"),

    # NEGATIVOS: deben seguir yendo a 'lugar'
    ("¿Qué monumentos puedo visitar?",          "lugar"),
    ("Cuéntame la historia del castillo",       "lugar"),
    ("¿Qué puedo ver en Jaén?",                 "lugar"),
    ("museos interesantes",                     "lugar"),
    ("iglesias y catedrales",                   "lugar"),
    ("parques y jardines",                      "lugar"),
    ("¿Qué hacer con niños?",                   "lugar"),
    ("miradores con vistas",                    "lugar"),
]

# (nombre A, nombre B, deben colapsar en la misma clave)
CASOS_NOMBRE: list[tuple[str, str, bool]] = [
    ("Basílica de San Ildefonso", "Admirar la Basílica de San Ildefonso",   True),
    ("Refugio antiaéreo de Jaén",
     "Visitar un Refugio Antiaéreo, una de las cosas que hacer",            True),
    ("Visitar el Parque del Seminario", "Parque seminario",                 True),
    ("Catedral de Jaén", "Visitar la Catedral de Jaén",                     True),
    ("Catedral de Jaén", "La Catedral de la Asunción de Jaén",              True),
    ("Palacio del Condestable Iranzo", "Palacio Del Condestable Iranzo",    True),

    # El hotel de la catedral NO es la catedral
    ("Catedral de Jaén", "Apartamentos La Catedral De Jaen",                False),
    ("Catedral de Jaén", "Restaurante La Catedral",                         False),
    ("Basílica de San Ildefonso", "Iglesia de San Bartolomé",               False),
    ("Hotel Xauen", "Hotel Infanta Cristina",                               False),
    ("Parque del Seminario", "Parque de la Alameda",                        False),
]


def main() -> None:
    print("\n" + "=" * ANCHO)
    print("  Agente geo — detección de tipo y normalización de entidades")
    print("=" * ANCHO)

    fallos = 0

    print(f"\n{'─' * ANCHO}\n  1. Detección del tipo de entidad\n{'─' * ANCHO}")
    for consulta, esperado in CASOS_TIPO:
        obtenido = _detectar_tipo_entidad(consulta)[0]
        correcto = obtenido == esperado
        fallos += not correcto
        print(f"  {'✓' if correcto else '✗'}  esperado={esperado:12s} "
              f"obtenido={obtenido:12s}  {consulta!r}")

    print(f"\n{'─' * ANCHO}\n  2. Normalización de nombres de entidad\n{'─' * ANCHO}")
    for nombre_a, nombre_b, deben_colapsar in CASOS_NOMBRE:
        clave_a, clave_b = normalizar_nombre_entidad(nombre_a), normalizar_nombre_entidad(nombre_b)
        correcto = (clave_a == clave_b) == deben_colapsar
        fallos += not correcto
        signo = "==" if deben_colapsar else "!="
        print(f"  {'✓' if correcto else '✗'}  {clave_a!r} {signo} {clave_b!r}")

    print("\n" + "=" * ANCHO)
    if fallos:
        print(f"  {fallos} caso(s) FALLIDO(s) de {len(CASOS_TIPO) + len(CASOS_NOMBRE)}.")
        print("=" * ANCHO)
        sys.exit(1)

    print(f"  Los {len(CASOS_TIPO) + len(CASOS_NOMBRE)} casos pasan correctamente.")
    print("=" * ANCHO)


if __name__ == "__main__":
    main()
