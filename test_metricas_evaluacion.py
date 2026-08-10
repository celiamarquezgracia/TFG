"""
test_metricas_evaluacion.py
============================
Pruebas de las métricas automáticas del marco de evaluación.

Las métricas son las que van a dar los números de la memoria, así que tienen
que estar tan probadas como el código que miden. Un extractor de nombres que
se coma la mitad de las menciones haría parecer que el sistema no alucina
nunca, y una validación estructural demasiado laxa daría por bueno cualquier
plan.

Los casos vienen de lo que apareció al construirlas:

  1. EXTRACCIÓN DE NOMBRES. "la Catedral de Jaén y los Baños Árabes" se leía
     como UNA sola mención mientras la conjunción contaba como enlace, y las
     dos entidades se perdían a la vez. También se comprueba que no se
     arrastra el principio de la frase siguiente ("...Santa Catalina. Este
     mirador...") y que un genérico suelto ("el Museo") no cuenta como sitio.

  2. CORRESPONDENCIA CON LA BASE. "Restaurante Casa Antonio" tiene que casar
     con la entidad "Casa Antonio", y "Iglesia de San Juan" NO puede casar con
     "Iglesia de San Bartolomé", que es el error que convertiría una
     alucinación en un acierto.

  3. RECONSTRUCCIÓN DEL PLAN desde el texto. Es lo que permite aplicarle al
     RAG de un solo paso las mismas comprobaciones que al sistema completo, y
     tiene que funcionar tanto con el Markdown del formateador propio como con
     la prosa del otro.

  4. VALIDEZ ESTRUCTURAL. Un caso por comprobación, cada uno rompiendo solo la
     suya. Incluye el alojamiento repetido, que NO es un error: es el mismo
     hotel todas las noches, y contarlo como parada repetida penalizaría justo
     lo que impone el validador.

Los bloques 1 y 3 son funciones puras. Los bloques 2 y 4 leen ChromaDB en
local, igual que 'test_geo_agente.py'. Ninguno necesita el servidor de modelos.

Ejecutar desde la raíz del proyecto:
    python test_metricas_evaluacion.py
"""

import os
import sys

os.environ["PYTHONUTF8"] = "1"
sys.stdout.reconfigure(encoding="utf-8")

from evaluacion.metricas import (
    distancia_a_la_referencia,
    extraer_menciones,
    localizar_entidad,
    menciones_fuera_de_la_base,
    parsear_plan_de_texto,
    validez_estructural,
)
from services.motor_busqueda_geo import normalizar_nombre_entidad

ANCHO = 72


# ---------------------------------------------------------------------------
# 1. Extracción de nombres de sitios
# ---------------------------------------------------------------------------
# (texto, menciones que tienen que salir)

CASOS_EXTRACCION: list[tuple[str, list[str]]] = [
    (
        "Te recomiendo la Catedral de Jaén y los Baños Árabes.",
        ["Catedral de Jaén", "Baños Árabes"],
    ),
    (
        "Puedes comer en el Restaurante Casa Antonio, muy cerca.",
        ["Restaurante Casa Antonio"],
    ),
    (
        "Sube al Castillo de Santa Catalina. Este mirador domina la ciudad.",
        ["Castillo de Santa Catalina"],
    ),
    (
        "El Museo está cerrado los lunes.",
        [],
    ),
    (
        "Visita el Palacio de Villardompardo y el Museo Íbero de Jaén.",
        ["Palacio de Villardompardo", "Museo Íbero de Jaén"],
    ),
    (
        "No hay ningún sitio que encaje con lo que buscas.",
        [],
    ),
]


# ---------------------------------------------------------------------------
# 2. Correspondencia con las entidades indexadas
# ---------------------------------------------------------------------------
# (mención, tiene que estar en la base)

CASOS_LOCALIZACION: list[tuple[str, bool]] = [
    ("Catedral de Jaén",              True),
    ("Baños Árabes",                  True),
    ("Restaurante Casa Antonio",      True),
    ("Castillo de Santa Catalina",    True),
    ("Palacio de Villardompardo",     True),
    ("Hotel Xauen",                   True),
    ("Museo de la Cerámica de Jaén",  False),
    ("Catedral de Sevilla",           False),
    ("Restaurante El Rincón Perdido", False),
]

# Parejas que NO pueden confundirse entre sí: la mención de la izquierda no
# debe resolverse en la entidad de la derecha.
CASOS_NO_CONFUNDIR: list[tuple[str, str]] = [
    ("Iglesia de San Juan",   "Iglesia de San Bartolomé"),
    ("Iglesia de San Andrés", "Iglesia de San Juan"),
]


# ---------------------------------------------------------------------------
# 3. Reconstrucción del plan desde el texto
# ---------------------------------------------------------------------------

MARKDOWN_FORMATEADOR = """# 🗺️  ITINERARIO — JAÉN
---
## 📅 ITINERARIO: DÍA 1

### 📍 Actividad
**🕐 10:00** — Catedral de Jaén
> Una joya del Renacimiento.

### 🍴 Almuerzo / Cena
**🕐 14:00** — Casa Antonio
> Cocina tradicional.

---
## 📅 ITINERARIO: DÍA 2

### 📍 Actividad
**🕐 11:00** — Baños Árabes
> El mayor conjunto de su clase.
"""

PROSA_BASELINE = """Aquí tienes un plan para tu visita.

Día 1:
- 09:30 Castillo de Santa Catalina (visita guiada)
- 14:00 Comida en Casa Herminia
- 18:00 Baños Árabes

Día 2:
- 10:00 Museo Íbero
- 21:00 Cena en Casa Antonio
"""

PROSA_SIN_HORAS = """Te sugiero empezar por la Catedral, seguir por los Baños
Árabes y terminar en el Castillo de Santa Catalina. Come donde te apetezca."""


# ---------------------------------------------------------------------------
# 4. Validez estructural
# ---------------------------------------------------------------------------
# Cada plan rompe UNA comprobación; el resto tienen que seguir en pie.

PLAN_CORRECTO = {
    "Día 1": [
        {"hora": "10:00", "nombre": "Catedral de Jaén",           "tipo": "monumento"},
        {"hora": "14:00", "nombre": "Casa Antonio",               "tipo": "restaurante"},
        {"hora": "17:00", "nombre": "Baños Árabes",               "tipo": "monumento"},
        {"hora": "21:00", "nombre": "Casa Herminia",              "tipo": "restaurante"},
    ],
}

PLAN_COMIDA_FUERA_DE_HORA = {
    "Día 1": [
        {"hora": "10:30", "nombre": "Casa Antonio",     "tipo": "restaurante"},
        {"hora": "12:00", "nombre": "Catedral de Jaén", "tipo": "monumento"},
    ],
}

PLAN_TRES_COMIDAS = {
    "Día 1": [
        {"hora": "14:00", "nombre": "Casa Antonio",  "tipo": "restaurante"},
        {"hora": "15:00", "nombre": "Casa Herminia", "tipo": "restaurante"},
        {"hora": "21:00", "nombre": "La Manchega",   "tipo": "restaurante"},
    ],
}

PLAN_DESORDENADO = {
    "Día 1": [
        {"hora": "17:00", "nombre": "Baños Árabes",     "tipo": "monumento"},
        {"hora": "10:00", "nombre": "Catedral de Jaén", "tipo": "monumento"},
    ],
}

PLAN_REPETIDO = {
    "Día 1": [
        {"hora": "10:00", "nombre": "Catedral de Jaén", "tipo": "monumento"},
        {"hora": "17:00", "nombre": "Catedral de Jaén", "tipo": "monumento"},
    ],
}

PLAN_HOTEL_REPETIDO = {
    "Día 1": [
        {"hora": "10:00", "nombre": "Catedral de Jaén", "tipo": "monumento"},
        {"hora": "23:00", "nombre": "Hotel Xauen",      "tipo": "hotel"},
    ],
    "Día 2": [
        {"hora": "11:00", "nombre": "Baños Árabes", "tipo": "monumento"},
        {"hora": "23:00", "nombre": "Hotel Xauen",  "tipo": "hotel"},
    ],
}

PLAN_INVENTADO = {
    "Día 1": [
        {"hora": "10:00", "nombre": "Museo de la Cerámica de Jaén", "tipo": "monumento"},
    ],
}

PLAN_SIN_HORA = {
    "Día 1": [
        {"hora": "",      "nombre": "Catedral de Jaén", "tipo": "monumento"},
        {"hora": "17:00", "nombre": "Baños Árabes",     "tipo": "monumento"},
    ],
}


def main() -> None:
    fallos = 0
    total  = 0

    print("=" * ANCHO)
    print("  PRUEBAS DE LAS MÉTRICAS DE EVALUACIÓN")
    print("=" * ANCHO)

    # -- 1 ------------------------------------------------------------------
    print(f"\n{'─' * ANCHO}\n  1. Extracción de nombres de sitios\n{'─' * ANCHO}")
    for texto, esperadas in CASOS_EXTRACCION:
        total += 1
        obtenidas = extraer_menciones(texto)
        correcto  = obtenidas == esperadas
        fallos   += not correcto
        print(f"  {'✓' if correcto else '✗'}  {texto[:52]!r}")
        if not correcto:
            print(f"       esperado: {esperadas}")
            print(f"       obtenido: {obtenidas}")

    # -- 2 ------------------------------------------------------------------
    print(f"\n{'─' * ANCHO}\n  2. Correspondencia con las entidades indexadas\n{'─' * ANCHO}")
    for mencion, deberia_existir in CASOS_LOCALIZACION:
        total += 1
        encontrada = localizar_entidad(mencion) is not None
        correcto   = encontrada == deberia_existir
        fallos    += not correcto
        estado = "en la base" if deberia_existir else "fuera de la base"
        print(f"  {'✓' if correcto else '✗'}  {mencion!r} ({estado})")
        if not correcto:
            print(f"       obtenido: {localizar_entidad(mencion)}")

    for mencion, prohibida in CASOS_NO_CONFUNDIR:
        total += 1
        entidad  = localizar_entidad(mencion)
        correcto = entidad is None or entidad["nombre"] != prohibida
        fallos  += not correcto
        print(f"  {'✓' if correcto else '✗'}  {mencion!r} no es {prohibida!r}")
        if not correcto:
            print(f"       obtenido: {entidad}")

    total += 1
    sin_sitios = menciones_fuera_de_la_base("Hola, ¿en qué puedo ayudarte?")
    correcto   = sin_sitios["tasa"] is None and sin_sitios["total"] == 0
    fallos    += not correcto
    print(f"  {'✓' if correcto else '✗'}  una respuesta sin sitios no tiene tasa (None, no 0)")

    total += 1
    mezcla   = menciones_fuera_de_la_base(
        "Visita la Catedral de Jaén y el Museo de la Cerámica de Jaén."
    )
    correcto = mezcla["total"] == 2 and mezcla["fuera"] == 1
    fallos  += not correcto
    print(f"  {'✓' if correcto else '✗'}  una de dos menciones fuera de la base -> tasa 0,5")
    if not correcto:
        print(f"       obtenido: {mezcla}")

    # -- 3 ------------------------------------------------------------------
    print(f"\n{'─' * ANCHO}\n  3. Reconstrucción del plan desde el texto\n{'─' * ANCHO}")

    total += 1
    plan     = parsear_plan_de_texto(MARKDOWN_FORMATEADOR)
    correcto = len(plan) == 2 and sum(len(p) for p in plan.values()) == 3
    fallos  += not correcto
    print(f"  {'✓' if correcto else '✗'}  Markdown del formateador: 2 días, 3 paradas")
    if not correcto:
        print(f"       obtenido: {plan}")

    total += 1
    plan     = parsear_plan_de_texto(PROSA_BASELINE)
    correcto = len(plan) == 2 and sum(len(p) for p in plan.values()) == 5
    fallos  += not correcto
    print(f"  {'✓' if correcto else '✗'}  prosa con días y horas: 2 días, 5 paradas")
    if not correcto:
        print(f"       obtenido: {plan}")

    total += 1
    plan     = parsear_plan_de_texto(PROSA_SIN_HORAS)
    correcto = plan == {}
    fallos  += not correcto
    print(f"  {'✓' if correcto else '✗'}  prosa sin horas: no hay plan que medir")
    if not correcto:
        print(f"       obtenido: {plan}")

    total += 1
    plan     = parsear_plan_de_texto(PROSA_BASELINE)
    primera  = next(iter(plan.values()))[0]
    correcto = primera["hora"] == "09:30" and "Castillo" in primera["nombre"]
    fallos  += not correcto
    print(f"  {'✓' if correcto else '✗'}  la primera parada conserva hora y nombre")
    if not correcto:
        print(f"       obtenido: {primera}")

    # -- 4 ------------------------------------------------------------------
    print(f"\n{'─' * ANCHO}\n  4. Validez estructural del itinerario\n{'─' * ANCHO}")

    comprobaciones = [
        ("plan correcto: las ocho comprobaciones",
         PLAN_CORRECTO, 1, "puntuacion", 1.0),
        ("comida a las 10:30 -> fuera de franja",
         PLAN_COMIDA_FUERA_DE_HORA, 1, "comidas_en_franja", False),
        ("tres comidas en un día -> tope superado",
         PLAN_TRES_COMIDAS, 1, "max_dos_comidas", False),
        ("paradas desordenadas -> sin orden cronológico",
         PLAN_DESORDENADO, 1, "orden_cronologico", False),
        ("misma visita dos veces -> parada repetida",
         PLAN_REPETIDO, 1, "sin_repetidas", False),
        ("mismo hotel las dos noches -> NO es repetición",
         PLAN_HOTEL_REPETIDO, 2, "sin_repetidas", True),
        ("parada que no existe -> no está respaldada",
         PLAN_INVENTADO, 1, "paradas_existen", False),
        ("parada sin hora -> falta el horario",
         PLAN_SIN_HORA, 1, "todas_con_hora", False),
        ("un día cuando se pedían dos -> días incorrectos",
         PLAN_CORRECTO, 2, "dias_correctos", False),
        ("plan vacío -> no hay plan",
         {}, 1, "hay_plan", False),
    ]

    for descripcion, plan, dias_esperados, clave, esperado in comprobaciones:
        total += 1
        resultado = validez_estructural(plan, dias_esperados)
        correcto  = resultado[clave] == esperado
        fallos   += not correcto
        print(f"  {'✓' if correcto else '✗'}  {descripcion}")
        if not correcto:
            print(f"       {clave}: esperado {esperado}, obtenido {resultado[clave]}")
            print(f"       completo: {resultado}")

    # La distancia se mide contra la propia Catedral: nombrarla desde ella
    # tiene que dar cero, y así se comprueba que el emparejamiento llega hasta
    # las coordenadas y no se queda en el nombre.
    total += 1
    entidad  = localizar_entidad("Catedral de Jaén")
    medida   = distancia_a_la_referencia(
        "Te recomiendo visitar la Catedral de Jaén.",
        entidad["lat"], entidad["lon"],
    )
    correcto = medida["localizadas"] == 1 and medida["media_km"] < 0.05
    fallos  += not correcto
    print(f"  {'✓' if correcto else '✗'}  distancia de la Catedral a sí misma: cero")
    if not correcto:
        print(f"       obtenido: {medida}")

    # Responder nombrando solo el sitio por el que se preguntaba daba cero
    # kilómetros y quedaba como la recomendación más certera posible, cuando
    # en realidad no se había recomendado nada. Le pasó al RAG de un solo paso
    # en cuatro de las diez preguntas geográficas.
    total += 1
    medida   = distancia_a_la_referencia(
        "El Museo Íbero es una visita imprescindible en Jaén.",
        entidad["lat"], entidad["lon"],
        excluir={normalizar_nombre_entidad("Recorrer el Museo Íbero")},
    )
    correcto = medida["media_km"] is None and medida["descartadas"] == 1
    fallos  += not correcto
    print(f"  {'✓' if correcto else '✗'}  nombrar solo la referencia no cuenta como recomendación")
    if not correcto:
        print(f"       obtenido: {medida}")

    print("\n" + "=" * ANCHO)
    if fallos:
        print(f"  {fallos} caso(s) FALLIDO(s) de {total}.")
        print("=" * ANCHO)
        sys.exit(1)

    print(f"  Los {total} casos pasan correctamente.")
    print("=" * ANCHO)


if __name__ == "__main__":
    main()
