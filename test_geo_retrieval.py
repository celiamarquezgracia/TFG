"""
test_geo_retrieval.py
=====================
Script de prueba para el motor de recuperación geo-semántica.

Ejecutar desde la raíz del proyecto:
    python test_geo_retrieval.py

Comprueba que la reordenación geográfica funciona correctamente mostrando
para cada resultado: nombre del sitio, distancia en km y fragmento de texto.
"""

import os
import sys

os.environ["PYTHONUTF8"] = "1"
sys.stdout.reconfigure(encoding="utf-8")

from services.motor_busqueda_geo import buscar_por_cercania

# ---------------------------------------------------------------------------
# Punto de origen: Catedral de Jaén
# ---------------------------------------------------------------------------
LAT_ORIGEN = 37.7650533
LON_ORIGEN = -3.7898078
ORIGEN_NOMBRE = "Catedral de Jaén"


def imprimir_resultados(titulo: str, resultados: list[dict]) -> None:
    """Imprime los resultados de una búsqueda de forma clara en consola."""
    ancho = 65
    print("\n" + "=" * ancho)
    print(f"  {titulo}")
    print(f"  Origen: {ORIGEN_NOMBRE} ({LAT_ORIGEN}, {LON_ORIGEN})")
    print("=" * ancho)

    if not resultados:
        print("  Sin resultados.")
        return

    for i, item in enumerate(resultados, start=1):
        print(f"\n  [{i}] {item['nombre']}")
        print(f"       Distancia : {item['distancia_km']:.3f} km desde el origen")
        # Mostrar los primeros 200 caracteres del texto para no saturar la consola
        texto_preview = item["texto"][:200].replace("\n", " ")
        print(f"       Fragmento : {texto_preview}...")

    print()


def main() -> None:
    print("\n" + "=" * 65)
    print("  Motor de Recuperación Geo-Semántica — Prueba")
    print("=" * 65)

    # -- Prueba 1: Lugares históricos cercanos a la Catedral -------------
    print("\n[INFO] Buscando lugares históricos cercanos...")
    resultados_lugares = buscar_por_cercania(
        query_texto="lugares históricos monumentos turísticos imprescindibles",
        lat_origen=LAT_ORIGEN,
        lon_origen=LON_ORIGEN,
        tipo_entidad="lugar",
        top_n=3,
    )
    imprimir_resultados(
        "TOP-3 LUGARES HISTÓRICOS MÁS CERCANOS",
        resultados_lugares,
    )

    # -- Prueba 2: Restaurantes cercanos a la Catedral -------------------
    print("[INFO] Buscando restaurantes cercanos...")
    resultados_restaurantes = buscar_por_cercania(
        query_texto="restaurante cocina andaluza tradicional tapas",
        lat_origen=LAT_ORIGEN,
        lon_origen=LON_ORIGEN,
        tipo_entidad="restaurante",
        top_n=3,
    )
    imprimir_resultados(
        "TOP-3 RESTAURANTES MÁS CERCANOS",
        resultados_restaurantes,
    )

    # -- Prueba 3: Hoteles cercanos a la Catedral ------------------------
    print("[INFO] Buscando hoteles cercanos...")
    resultados_hoteles = buscar_por_cercania(
        query_texto="hotel alojamiento céntrico confortable",
        lat_origen=LAT_ORIGEN,
        lon_origen=LON_ORIGEN,
        tipo_entidad="hotel",
        top_n=3,
    )
    imprimir_resultados(
        "TOP-3 HOTELES MÁS CERCANOS",
        resultados_hoteles,
    )

    print("=" * 65)
    print("  Prueba completada.")
    print("=" * 65 + "\n")


if __name__ == "__main__":
    main()
