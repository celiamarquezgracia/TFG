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

  3. PUNTO DE REFERENCIA. 'ubicacion_actual' no la escribía ningún nodo, así
     que la búsqueda salía siempre de la Plaza de Santa María. Ante "¿dónde
     comer cerca del Parque del Bulevar?" el asistente devolvía los
     restaurantes de la Catedral —a 2,25 km— con sus distancias reales al
     centro, y encima afirmaba no saber dónde estaba el turista. Se comprueba
     que la zona se extrae del mensaje, que las frases que NO son zonas
     ("por la noche", "cerca de aquí") no se cuelan, y que las que sí lo son
     acaban en las coordenadas correctas.

  4. SEGUIMIENTOS QUE NO DICEN NADA. "Dime otros" y "Conde duque" no nombran
     el tipo de sitio, así que caían al valor por defecto ('lugar'): la
     búsqueda devolvía monumentos y el modelo, al que se le seguían pidiendo
     restaurantes, se inventaba cinco con nombres plausibles y distancias
     redondas ("La Taberna del Bulevar", a 200 metros). Se comprueba que el
     tipo se marca como heredable justo en esos casos y explícito en los
     demás, y que las peticiones de continuación se reconocen.

  5. MENSAJES QUE NO PIDEN NADA. Contestar "centro histórico" a la pregunta
     de qué zona quiere se entiende en la conversación, pero por sí solo no
     es una petición: el modelo se ponía a describir el barrio, con
     distancias inventadas, en vez de listar los hoteles que ya tenía en el
     contexto. Se comprueba cuándo hay que reescribir la petición.

No necesita red ni el servidor de modelos. Los bloques 1 a 5 son funciones
puras; los dos últimos solo leen ChromaDB en local, igual que
'test_validador_itinerario.py'.

Ejecutar desde la raíz del proyecto:
    python test_geo_agente.py
"""

import os
import sys

os.environ["PYTHONUTF8"] = "1"
sys.stdout.reconfigure(encoding="utf-8")

from agents.geo_agent import (
    _detectar_tipo_entidad,
    _es_mensaje_sin_peticion,
    _es_peticion_de_mas,
)
from services.motor_busqueda_geo import normalizar_nombre_entidad
from services.resolutor_ubicacion import (
    extraer_referencia_locativa,
    obtener_mapa_referencias,
    resolver_punto_referencia,
)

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

# (mensaje, referencia esperada o None si el mensaje no nombra ninguna zona)
CASOS_EXTRACCION: list[tuple[str, str | None]] = [
    # Marcadores locativos habituales
    ("Donde puedo comer cerca del parque del bulevar?", "parque del bulevar"),
    ("restaurantes en la zona del bulevar",             "bulevar"),
    ("hoteles junto a la Catedral",                     "catedral"),
    ("algo de tapas al lado de los Baños Árabes",       "banos arabes"),
    ("que ver en el Bulevar",                           "bulevar"),
    ("un hotel en el centro historico",                 "centro historico"),

    # La frase del sitio termina donde empieza otra idea
    ("tapas cerca de San Ildefonso pero baratas",       "san ildefonso"),
    ("comer cerca del castillo y que sea economico",    "castillo"),

    # NEGATIVOS: hay marcador, pero detrás no hay ninguna zona del mapa.
    # Si estos se colaran, el asistente pediría al turista que concretara el
    # barrio cuando lo único que ha dicho es a qué hora quiere cenar.
    ("quiero cenar por la noche",            None),
    ("donde ceno el sabado por la noche",    None),
    ("un sitio para comer cerca de aqui",    None),
    ("restaurantes cerca de mi hotel",       None),
    ("que restaurantes hay en la ciudad",    None),
    ("restaurantes en la zona",              None),
    ("donde puedo comer?",                   None),
    ("Recomiéndame un hotel",                None),
]

# (mensaje, nombre esperado de la entidad o None si no debe resolverse)
CASOS_RESOLUCION: list[tuple[str, str | None]] = [
    # La consulta de la captura que destapó el fallo
    ("Donde puedo comer cerca del parque del bulevar?", "Parque del bulevar"),

    # Alias coloquiales de zona
    ("restaurantes en la zona del bulevar",   "Parque del bulevar"),
    ("un hotel en el centro historico",       "Catedral de la Asunción"),
    ("comer cerca del barrio de la Magdalena", "Iglesia de la Magdalena"),

    # Entidades nombradas tal cual
    ("cenar por el Castillo de Santa Catalina", "Castillo de Santa Catalina"),
    ("hoteles cerca de los Baños Árabes",       "Baños Árabes"),

    # El verbo con que la guía tituló la ficha no debe llegar al turista:
    # la entidad se indexó como "Visitar el Parque del Seminario".
    ("sitios cerca del Parque del Seminario", "Parque del Seminario"),

    # Preferir el LUGAR sobre el negocio que comparte nombre: "bulevar" está
    # también en el restaurante "Almirez Bulevar", y un local no es una zona.
    ("donde comer por el bulevar", "Parque del bulevar"),

    # NO resolubles: la estación no está en la base, y la Plaza de la
    # Constitución sí, pero geocodificada a 35 km de Jaén. En ambos casos hay
    # que reconocerlo, no medir distancias desde un punto equivocado.
    ("comer cerca de la estacion de autobuses",   None),
    ("comer cerca de la plaza de la constitucion", None),

    # SEGUNDA PASADA: el nombre del sitio va sin marcador locativo delante.
    # El primer caso es literal de una conversación real; el marcador
    # ("cerca de") apuntaba a un deíctico y el nombre estaba al principio, así
    # que no se veía ninguna referencia y se arrastraba la del turno anterior:
    # el asistente respondía con distancias al Bulevar mientras hablaba de la
    # plaza Conde Duque, a 1,95 km de allí.
    ("Conde Duque, quiero un restaurante cerca de ahi", "Cervecería Conde Duque"),
    ("Baños Arabes",                                   "Baños Árabes"),
    ("el bulevar",                                     "Parque del bulevar"),

    # Con el nombre de la ciudad detrás. 'normalizar_nombre_entidad' solo
    # descarta "jaen" cuando quedan dos palabras con contenido, así que
    # "el centro de Jaén" se quedaba en "centro jaen" y no alcanzaba el alias.
    ("Dime hoteles por el centro de jaen", "Catedral de la Asunción"),
    ("que ver por el castillo de jaen",    "Castillo de Santa Catalina"),
    ("hoteles cerca del museo de jaen",    "Museo de Jaén"),

    # El barrido NO puede dispararse con cualquier frase: sin marcador no hay
    # ninguna pista de que el turista esté señalando un sitio.
    ("quiero cenar en una iglesia",       None),
    ("un restaurante barato",             None),
    ("que monumentos puedo visitar",      None),
    ("cuentame sobre el aceite de oliva", None),
    ("hola buenas tardes",                None),
    ("muchas gracias por todo",           None),
]

# Entidades que existen en la colección pero cuyas coordenadas caen fuera de
# Jaén. Hay que distinguirlas de las desconocidas: al turista se le da un
# motivo distinto, y el arreglo de fondo también lo es (corregir el dato).
CASOS_COORDENADAS_MALAS: list[str] = [
    "quiero comer cerca de la plaza de la constitucion",
    "plaza de la constitucion",
]

# (mensaje, ¿pide más de lo mismo?)
CASOS_PETICION_MAS: list[tuple[str, bool]] = [
    ("dime otros",                    True),
    ("dame mas",                      True),
    ("y otros mas",                   True),
    ("¿tienes alguno más?",           True),
    ("enséñame más opciones",         True),
    ("quiero algo diferente",         True),
    ("otras alternativas",            True),

    # No piden continuación: son preguntas con contenido propio
    ("Donde puedo comer por el bulevar?", False),
    ("Recomiéndame un hotel",             False),
    ("Conde duque",                       False),
    ("hola",                              False),
]

# (mensaje, tipo esperado, ¿el mensaje dice el tipo explícitamente?)
# El tercer valor es el que decide si se hereda el tipo del turno anterior.
# Marcarlo mal tiene consecuencias en cadena: un "dime otros" tomado como
# petición explícita de 'lugar' recuperaba monumentos mientras la
# conversación iba de restaurantes, y el modelo, sin un solo restaurante en
# el contexto, se los inventaba.
CASOS_TIPO_EXPLICITO: list[tuple[str, str, bool]] = [
    ("Donde puedo comer por el bulevar?",  "restaurante", True),
    ("Recomiéndame un hotel",              "hotel",       True),
    ("¿Qué monumentos puedo visitar?",     "lugar",       True),
    ("que ver en Jaen",                    "lugar",       True),
    ("museos interesantes",                "lugar",       True),

    # Sin tipo: hay que heredarlo, no darlo por 'lugar'
    ("dime otros",                         "lugar",       False),
    ("dame mas",                           "lugar",       False),
    ("Conde duque",                        "lugar",       False),
    ("y por ahi?",                         "lugar",       False),
]

# (mensaje ya SIN la mención de la zona, ¿hay que reescribir la petición?)
# Contestar "centro histórico" a la pregunta de qué zona quiere se entiende
# en la conversación, pero por sí solo no pide nada: el modelo se ponía a
# describir el barrio, con distancias inventadas, en vez de listar los
# hoteles que tenía delante.
CASOS_SIN_PETICION: list[tuple[str, bool]] = [
    ("",                        True),   # "centro historico"
    ("  ",                      True),   # "Conde duque"
    ("el ",                     True),   # "el bulevar"
    ("y por ",                  True),
    ("dime hoteles por el ",    False),
    ("donde puedo comer cerca del ", False),
    ("recomiendame un hotel",   False),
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

    print(f"\n{'─' * ANCHO}\n  3. ¿El mensaje dice el tipo, o hay que heredarlo?\n{'─' * ANCHO}")
    for consulta, esperado, explicito_esperado in CASOS_TIPO_EXPLICITO:
        tipo, _, explicito = _detectar_tipo_entidad(consulta)
        correcto = tipo == esperado and explicito == explicito_esperado
        fallos += not correcto
        marca = "explícito" if explicito else "se hereda"
        print(f"  {'✓' if correcto else '✗'}  {tipo:12s} {marca:10s} ← {consulta!r}")
        if not correcto:
            print(f"       esperado: {esperado!r}, explícito={explicito_esperado}")

    print(f"\n{'─' * ANCHO}\n  4. Peticiones de más opciones\n{'─' * ANCHO}")
    for consulta, esperado_mas in CASOS_PETICION_MAS:
        obtenido = _es_peticion_de_mas(consulta)
        correcto = obtenido == esperado_mas
        fallos += not correcto
        print(f"  {'✓' if correcto else '✗'}  {str(obtenido):5s} ← {consulta!r}")

    print(f"\n{'─' * ANCHO}\n  5. Mensajes que no piden nada por sí solos\n{'─' * ANCHO}")
    for resto, esperado_reescribir in CASOS_SIN_PETICION:
        obtenido = _es_mensaje_sin_peticion(resto)
        correcto = obtenido == esperado_reescribir
        fallos += not correcto
        print(f"  {'✓' if correcto else '✗'}  reescribir={str(obtenido):5s} ← resto={resto!r}")

    print(f"\n{'─' * ANCHO}\n  6. Extracción de la zona de referencia\n{'─' * ANCHO}")
    for consulta, esperado in CASOS_EXTRACCION:
        obtenido = extraer_referencia_locativa(consulta)
        correcto = obtenido == esperado
        fallos += not correcto
        print(f"  {'✓' if correcto else '✗'}  {str(esperado)!r:22s} ← {consulta!r}")
        if not correcto:
            print(f"       obtenido: {obtenido!r}")

    total = (len(CASOS_TIPO) + len(CASOS_NOMBRE) + len(CASOS_EXTRACCION)
             + len(CASOS_TIPO_EXPLICITO) + len(CASOS_PETICION_MAS)
             + len(CASOS_SIN_PETICION))

    print(f"\n{'─' * ANCHO}\n  7. Resolución a coordenadas (necesita ChromaDB)\n{'─' * ANCHO}")
    if not obtener_mapa_referencias():
        print("  ⚠  ChromaDB no disponible: bloque omitido.")
        print("     Ejecuta desde la raíz del proyecto, con ./chroma_db2 presente.")
    else:
        total += len(CASOS_RESOLUCION)
        for consulta, esperado in CASOS_RESOLUCION:
            punto    = resolver_punto_referencia(consulta)
            obtenido = punto["nombre"] if punto and punto["resuelto"] else None
            correcto = obtenido == esperado
            fallos  += not correcto
            detalle  = (
                f"{obtenido} ({punto['lat']:.5f}, {punto['lon']:.5f})"
                if obtenido else "no situada"
            )
            print(f"  {'✓' if correcto else '✗'}  {detalle:52s} ← {consulta!r}")
            if not correcto:
                print(f"       esperado: {esperado!r}")

        total += len(CASOS_COORDENADAS_MALAS)
        print(f"\n{'─' * ANCHO}\n  8. Entidades con coordenadas fuera de Jaén\n{'─' * ANCHO}")
        for consulta in CASOS_COORDENADAS_MALAS:
            punto    = resolver_punto_referencia(consulta)
            correcto = (
                punto is not None
                and not punto["resuelto"]
                and punto.get("coords_invalidas") is True
            )
            fallos += not correcto
            print(f"  {'✓' if correcto else '✗'}  {consulta!r}")
            if not correcto:
                print(f"       obtenido: {punto!r}")

    print("\n" + "=" * ANCHO)
    if fallos:
        print(f"  {fallos} caso(s) FALLIDO(s) de {total}.")
        print("=" * ANCHO)
        sys.exit(1)

    print(f"  Los {total} casos pasan correctamente.")
    print("=" * ANCHO)


if __name__ == "__main__":
    main()
