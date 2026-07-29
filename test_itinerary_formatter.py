"""
test_itinerary_formatter.py
============================
Script de prueba para el servicio de formateo de itinerarios.

Verifica que 'formatear_itinerario_a_markdown' genera correctamente
el Markdown esperado con todos sus elementos visuales:
  - Cabecera de día
  - Bloques por tipo de actividad (lugar, restaurante)
  - Líneas de desplazamiento en metros
  - Bloques de advertencia horaria

Ejecutar desde la raíz del proyecto:
    python test_itinerary_formatter.py
"""

import os
import sys

os.environ["PYTHONUTF8"] = "1"
sys.stdout.reconfigure(encoding="utf-8")

from services.formateador_itinerario import formatear_itinerario_a_markdown

ANCHO = 65


def main() -> None:
    print("\n" + "=" * ANCHO)
    print("  Servicio de Formateo de Itinerarios — Prueba")
    print("=" * ANCHO)

    # ----------------------------------------------------------------
    # Itinerario de prueba con dos actividades
    # ----------------------------------------------------------------
    itinerario = {
        "destino": "Jaén",
        "dias": {
            "Sábado": [
                {
                    "hora":                        "10:00 - 11:30",
                    "tipo":                        "lugar",
                    "nombre":                      "Catedral de la Asunción",
                    "descripcion":                 "Joya del Renacimiento español. "
                                                   "Considerada la catedral renacentista "
                                                   "más importante de España, su fachada "
                                                   "principal es una obra maestra de Andrés "
                                                   "de Vandelvira.",
                    "distancia_desde_anterior_km": 0.0,
                    "advertencia":                 False,
                    "mensaje_horario":             "Confirmado: dentro del rango 10:00–14:00.",
                },
                {
                    "hora":                        "14:00 - 15:30",
                    "tipo":                        "restaurante",
                    "nombre":                      "Panaceite",
                    "distancia_desde_anterior_km": 0.35,
                    "advertencia":                 True,
                    "mensaje_horario":             "Horario estacional o ambiguo detectado. "
                                                   "Se recomienda llamar antes de ir.",
                },
            ]
        },
    }

    # ----------------------------------------------------------------
    # Generar y mostrar el Markdown
    # ----------------------------------------------------------------
    resultado = formatear_itinerario_a_markdown(itinerario)

    print("\n" + "─" * ANCHO)
    print("  RESULTADO MARKDOWN GENERADO:")
    print("─" * ANCHO + "\n")
    print(resultado)

    # ----------------------------------------------------------------
    # Verificaciones con asserts
    # ----------------------------------------------------------------
    print("─" * ANCHO)
    print("  Verificando elementos clave...\n")

    elementos = {
        "Encabezado de día":          "## 📅",
        "Bloque de lugar (monumento)":"🏛️",
        "Bloque de restaurante":      "🍴",
        "Línea de desplazamiento":    "🚶 Desplazamiento",
        "Bloque de advertencia":      "⚠️ **Nota del guía:**",
        "Nombre del destino":         "JAÉN",
        "Nombre del monumento":       "Catedral de la Asunción",
        "Nombre del restaurante":     "Panaceite",
        "Distancia en metros":        "350 metros",
    }

    for descripcion_check, fragmento in elementos.items():
        assert fragmento in resultado, (
            f"FALLO: no se encontró '{fragmento}' en el Markdown generado."
        )
        print(f"  ✓  {descripcion_check}")

    print("\n" + "=" * ANCHO)
    print("  Todos los elementos verificados correctamente.")
    print("=" * ANCHO + "\n")


if __name__ == "__main__":
    main()
