"""
chat_loop.py
=============
Script de conversación interactiva con el asistente turístico de Jaén.

Ejecutar desde la raíz del proyecto:
    python chat_loop.py

Flujo de cada turno:
  1. Lee el mensaje del usuario por teclado.
  2. Lo añade al historial del estado (AgentState).
  3. Invoca el grafo compilado (app).
  4. Imprime la respuesta del asistente.
  5. Si hay un itinerario nuevo o actualizado, lo renderiza en Markdown.
  6. Repite hasta que el usuario escriba 'salir' o pulse Ctrl+C.
"""

import os
import sys

os.environ["PYTHONUTF8"] = "1"
sys.stdout.reconfigure(encoding="utf-8")

from agents.graph import app
from agents.state import estado_inicial
from langchain_core.messages import AIMessage, HumanMessage
from services.formateador_itinerario import formatear_itinerario_a_markdown

# ---------------------------------------------------------------------------
# Constantes de presentación
# ---------------------------------------------------------------------------
ANCHO       = 68
SEP         = "─" * ANCHO
SEP_GRUESO  = "═" * ANCHO
NOMBRE_BOT  = "🏛️  Jaén Assistant"


def _imprimir_bienvenida() -> None:
    print()
    print(SEP_GRUESO)
    print(f"  {NOMBRE_BOT}")
    print(f"  Tu guía turístico inteligente por Jaén, España")
    print(SEP_GRUESO)
    print("  Puedes preguntarme sobre monumentos, historia, gastronomía,")
    print("  pedir recomendaciones cercanas o pedirme un plan de viaje.")
    print(f"  Escribe 'salir' o pulsa Ctrl+C para terminar.")
    print(SEP)
    print()


def _imprimir_respuesta(texto: str) -> None:
    print()
    print(f"  🤖 {NOMBRE_BOT}:")
    print(SEP)
    for linea in texto.splitlines():
        print(f"  {linea}")
    print(SEP)
    print()


def _imprimir_itinerario(itinerario_dict: dict) -> None:
    """Renderiza el itinerario en Markdown si tiene días con actividades."""
    dias = itinerario_dict.get("dias", {})
    if not dias:
        return

    print()
    print("  📋 ITINERARIO GENERADO:")
    print(SEP_GRUESO)
    markdown = formatear_itinerario_a_markdown(itinerario_dict)
    for linea in markdown.splitlines():
        print(f"  {linea}")
    print(SEP_GRUESO)
    print()


def _itinerario_fue_actualizado(estado_anterior: dict, estado_nuevo: dict) -> bool:
    """Devuelve True si el itinerario cambió entre dos estados."""
    dias_ant = estado_anterior.get("itinerario_actual", {}).get("dias", {})
    dias_nvo = estado_nuevo.get("itinerario_actual", {}).get("dias", {})
    return dias_nvo != dias_ant


def main() -> None:
    import time  # ⏱️ Importamos el módulo de tiempo aquí dentro

    _imprimir_bienvenida()

    # El estado persiste entre turnos: acumula mensajes, itinerario y contexto
    estado: dict = estado_inicial()

    while True:
        # ── Leer mensaje del usuario ───────────────────────────────────────
        try:
            entrada = input("   💬 Tú: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n\n   👋 ¡Hasta pronto! Espero haberte ayudado a descubrir Jaén.\n")
            break

        if not entrada:
            continue

        if entrada.lower() in {"salir", "exit", "quit", "adiós", "adios", "bye"}:
            print("\n   👋 ¡Hasta pronto! Espero haberte ayudado a descubrir Jaén.\n")
            break

        # ── Añadir el mensaje al historial del estado ──────────────────────
        estado["messages"].append(HumanMessage(content=entrada))
        estado_antes = {
            "itinerario_actual": estado.get("itinerario_actual", {})
        }

        # ── Invocar el grafo ───────────────────────────────────────────────
        print(f"\n   ⏳ Pensando...\n")
        try:
            # ⏱️ 1. CAPTURAMOS EL TIEMPO JUSTO ANTES DE INVOCAR A LA IA
            tiempo_inicio = time.time()
            
            estado = app.invoke(estado)
            
            # ⏱️ 2. CAPTURAMOS EL TIEMPO JUSTO AL TERMINAR
            tiempo_fin = time.time()
            latencia_total = tiempo_fin - tiempo_inicio
            
        except Exception as exc:
            print(f"\n   ❌ Error en el grafo: {exc}\n")
            # Eliminar el último HumanMessage para no contaminar el historial
            estado["messages"] = estado["messages"][:-1]
            continue

        # ── Extraer y mostrar la última respuesta del asistente ────────────
        # El último de la lista no vale: el aviso del itinerario lleva un id
        # fijo y 'add_messages' lo sustituye en la posición que ya ocupaba, de
        # modo que a partir del segundo turno de plan la lista acaba en la
        # pregunta del turista. Hay que buscar hacia atrás la del asistente.
        mensajes = estado.get("messages", [])
        ultima_respuesta = next(
            (m.content for m in reversed(mensajes) if isinstance(m, AIMessage)),
            "",
        )
        if ultima_respuesta:
            _imprimir_respuesta(ultima_respuesta)

        # ── Mostrar el itinerario si fue generado o actualizado ────────────
        itinerario_actual = estado.get("itinerario_actual", {})
        if _itinerario_fue_actualizado(estado_antes, estado):
            _imprimir_itinerario(itinerario_actual)

        # ── Mostrar intención detectada (modo debug, comentar si molesta) ──
        intencion = estado.get("intencion_detectada", "")
        if intencion:
            print(f"   ℹ️  [Intención: {intencion}]")
            # ⏱️ 3. PINTAMOS EL CRONÓMETRO EN LA TERMINAL AL FINAL DEL TURNO
            print(f"   ⏱️  [CRONÓMETRO] La IA ha tardado exactamente: {latencia_total:.3f} segundos.")
            print()


if __name__ == "__main__":
    main()