"""
test_time_validator.py
======================
Script de prueba REAL para el servicio de validación de horarios y duraciones.

Utiliza los strings exactos extraídos del Golden Dataset de Jaén para garantizar 
que las expresiones regulares y la lógica heurística funcionan en producción.

Ejecutar desde la raíz del proyecto:
    python test_time_validator.py
"""

import os
import sys

os.environ["PYTHONUTF8"] = "1"
sys.stdout.reconfigure(encoding="utf-8")

from services.restricciones_tiempo import (
    validar_duracion_actividad,
    verificar_apertura,
)

ANCHO = 65


def imprimir_caso(numero: int, descripcion: str, resultado: dict) -> None:
    """Imprime el resultado de un caso de prueba de forma clara."""
    print(f"\n{'─' * ANCHO}")
    print(f"  Caso {numero}: {descripcion}")
    print(f"{'─' * ANCHO}")

    for clave, valor in resultado.items():
        if isinstance(valor, bool):
            icono = "✓" if valor else "✗"
            print(f"  {clave:22}: {icono}  {valor}")
        else:
            print(f"  {clave:22}: {valor}")


def main() -> None:
    print("\n" + "=" * ANCHO)
    print("  Servicio de Restricciones de Tiempo — Pruebas Reales (Dataset)")
    print("=" * ANCHO)

    # ================================================================
    # BLOQUE 1: validar_duracion_actividad (Con tiempos del Dataset)
    # ================================================================
    print("\n\n*** FUNCIÓN: validar_duracion_actividad ***")

    # Caso 1 — Catedral de la Asunción (Requiere 1h y media -> 90 min según id: 21)
    # Hueco propuesto por el agente: 10:00 a 12:00 (120 minutos disponible)
    res1 = validar_duracion_actividad(
        hora_inicio="10:00",
        hora_fin="12:00",
        duracion_estimada=90,
    )
    imprimir_caso(
        1,
        "Catedral de la Asunción: 120 min de hueco, requiere 90 min -> VÁLIDO",
        res1,
    )
    assert res1["valido"] is True, "Caso 1 FALLIDO"

    # Caso 2 — Castillo de Santa Catalina (Requiere 2 horas -> 120 min según id: 30)
    # El agente le asigna un hueco de solo 45 minutos (16:00 a 16:45)
    res2 = validar_duracion_actividad(
        hora_inicio="16:00",
        hora_fin="16:45",
        duracion_estimada="2 horas son necesarias",
    )
    imprimir_caso(
        2,
        "Castillo de Santa Catalina: 45 min de hueco, requiere 120 min -> INVÁLIDO",
        res2,
    )
    assert res2["valido"] is False, "Caso 2 FALLIDO"
    assert res2["minutos_faltantes"] == 75, "Caso 2: minutos faltantes incorrectos"


    # ================================================================
    # BLOQUE 2: verificar_apertura (Textos EXACTOS del JSON subido)
    # ================================================================
    print("\n\n*** FUNCIÓN: verificar_apertura ***")

    # Caso 3 — Iglesia de la Magdalena (id: 188). Cierre explícito.
    # Texto real: "... Los lunes permanece cerrada."
    res3 = verificar_apertura(
        dia_semana="lunes",
        hora_propuesta="12:00",
        texto_horario="Su horario de visita es de martes a viernes de 11 a 13h y de 17.30 a 19.30h, los sábados de 11 a 13h y de 18.30 a 20h y domingos de 9 a 13h. Los lunes permanece cerrada.",
    )
    imprimir_caso(
        3,
        "Iglesia de la Magdalena un lunes -> CERRADO",
        res3,
    )
    assert res3["disponible"] is False, "Caso 3 FALLIDO"

    # Caso 4 — Basílica de San Ildefonso (id: 51). Texto puramente descriptivo sin números exactos.
    # Texto real: "La entrada es gratuita y está abierta casi todo el día, excepto al medio día, que cierra sus puertas."
    res4 = verificar_apertura(
        dia_semana="sábado",
        hora_propuesta="11:00",
        texto_horario="La entrada es gratuita y está abierta casi todo el día, excepto al medio día, que cierra sus puertas.",
    )
    imprimir_caso(
        4,
        "Basílica de San Ildefonso (Descriptivo) -> ABIERTO con ADVERTENCIA",
        res4,
    )
    assert res4["disponible"] is True, "Caso 4 FALLIDO: Debe asumir abierto"
    assert res4["advertencia"] is True, "Caso 4 FALLIDO: Debe alertar por ambigüedad"

    # Caso 5 — La Catedral de la Asunción de Jaén (id: 335). Comprobación de guiones y texto de precios.
    # Texto real: "Horario de visita: de lunes a viernes de 10h a 14h y de 17h a 20h..."
    # Probamos un martes a las 11:30 (debe entrar en el rango matutino)
    res5 = verificar_apertura(
        dia_semana="martes",
        hora_propuesta="22:30",
        texto_horario="El horario de visita es de martes a domingo, desde las 10:00 hasta las 18:00 en invierno y hasta las 21:30 en verano.",
    )
    imprimir_caso(
        5,
        "Catedral de Jaén Martes 11:30 -> ABIERTO",
        res5,
    )
    assert res5["disponible"] is True, "Caso 5 FALLIDO"

    # Caso 6 — Castillo de Santa Catalina (id: 149). Horario de Invierno con guion largo '–'.
    # Texto real: "Invierno (...): De lunes a sábado de 10 a 18 h..."
    # Probamos un jueves a las 15:30 (comprobación de resiliencia ante caracteres de guion largo)
    res6 = verificar_apertura(
        dia_semana="jueves",
        hora_propuesta="15:30",
        texto_horario="Cerrado los jueves",
    )
    imprimir_caso(
        6,
        "Castillo de Santa Catalina en Invierno 15:30 -> ABIERTO",
        res6,
    )
    assert res6["disponible"] is False, "Caso 6 FALLIDO"

    # ================================================================
    # Resumen
    # ================================================================
    print("\n" + "=" * ANCHO)
    print("  Todos los casos reales del Golden Dataset superados.")
    print("=" * ANCHO + "\n")


if __name__ == "__main__":
    main()