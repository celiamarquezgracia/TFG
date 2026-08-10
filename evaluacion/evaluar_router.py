"""
evaluacion/evaluar_router.py
=============================
Precisión de enrutado del router, en forma de matriz 4x4.

QUÉ MIDE
---------
El router es la única pieza del sistema que no tiene alternativa: si clasifica
mal la intención, da igual lo bien que trabajen los demás nodos, porque la
pregunta acaba en el que no era. Un "gracias" enviado al agente geo devuelve
una lista de restaurantes que nadie ha pedido, y una petición de itinerario
enviada a `knowledge` devuelve un párrafo en vez de un plan.

Se ejecuta SOLO el nodo router, sin recorrer el grafo entero: es lo único que
se está midiendo y así una tanda completa cuesta cuarenta llamadas en vez de
cuarenta turnos.

CÓMO SE LEE LA MATRIZ
----------------------
Las filas son la intención esperada y las columnas la que dedujo el router. La
diagonal son los aciertos. Los errores importan de forma desigual, y por eso se
enseñan por separado en vez de resumirlos en un solo número:

  - mandar una conversación a un nodo que recomienda molesta al turista;
  - confundir 'pregunta_libre' con 'recomendacion_geo' se nota menos, porque
    los dos acaban contestando sobre sitios de Jaén;
  - fallar 'planificar_itinerario' se ve enseguida, porque no aparece plan.

USO
----
    ./.venv310/Scripts/python.exe -m evaluacion.evaluar_router
    ./.venv310/Scripts/python.exe -m evaluacion.evaluar_router --modelos apertus grande
"""

import argparse
import json
import logging
import time
from datetime import datetime
from pathlib import Path

from agents.conversational_agent import agente_conversacional
from agents.state import estado_inicial
from config import MODELO_CHAT_POR_DEFECTO, modelo_chat, usar_modelo_chat
from evaluacion.preguntas import INTENCIONES, PREGUNTAS
from langchain_core.messages import HumanMessage

logger = logging.getLogger(__name__)

# Modelos entre los que se puede barrer. El nombre corto es el que se escribe
# en la línea de órdenes; el largo es el identificador del servidor alemán.
#
# 'grande' es GPT-OSS-120b porque ya se usó como juez en la evaluación con
# RAGAS, así que la memoria puede comparar sus resultados con los que ya tiene
# escritos en vez de introducir un modelo más del que no se sabe nada.
MODELOS: dict[str, str] = {
    "apertus": MODELO_CHAT_POR_DEFECTO,
    "grande":  "01 - GPT-OSS-120b - an open model released by OpenAI in August 2025",
}

# Segundos entre preguntas. El endpoint tiene limitador de ráfagas y responde
# 429 cuando se le lanzan peticiones seguidas; sin esta pausa los fallos del
# servidor se confunden con fallos de clasificación.
#
# Con un segundo no bastaba. En la primera tanda completa, el RAG de un solo
# paso —que contesta en 2-4 s, mucho más rápido que un turno del grafo— agotó
# el cupo en la pregunta 11 y se llevó por delante los veinte turnos
# siguientes: veinte errores seguidos que no tenían nada que ver con su
# arquitectura. Cuatro segundos aguantan la tanda entera.
PAUSA_ENTRE_PREGUNTAS: float = 4.0

# Espera antes de repetir un turno que se topó con el limitador. Va creciendo:
# 15 s, 30 s, 60 s.
ESPERAS_TRAS_429: tuple[int, ...] = (15, 30, 60)

CARPETA_RESULTADOS = Path("evaluacion/resultados")


def clasificar(pregunta: str) -> str:
    """
    Pasa una pregunta por el router y devuelve la intención que deduce.

    Parámetros
    ----------
    pregunta : str
        Mensaje del turista, sin historial: cada pregunta se juzga sola.

    Retorna
    -------
    str
        Una de las cuatro intenciones, o 'error' si la llamada falló.
    """
    estado = estado_inicial()
    estado["messages"] = [HumanMessage(content=pregunta)]

    try:
        salida = agente_conversacional(estado)
    except Exception as exc:
        logger.error("[Router] Fallo al clasificar '%s': %s", pregunta[:40], exc)
        return "error"

    return salida.get("intencion_detectada", "error")


def evaluar_modelo(nombre_corto: str) -> dict:
    """
    Clasifica el conjunto entero con un modelo y arma la matriz.

    Parámetros
    ----------
    nombre_corto : str
        Clave de `MODELOS`.

    Retorna
    -------
    dict
        {'modelo', 'aciertos', 'total', 'exactitud', 'matriz', 'detalle'}.
    """
    anterior = usar_modelo_chat(MODELOS[nombre_corto])
    print(f"\n### Modelo: {nombre_corto} ({modelo_chat()})")

    etiquetas = list(INTENCIONES) + ["error"]
    matriz    = {esperada: {obtenida: 0 for obtenida in etiquetas}
                 for esperada in INTENCIONES}
    detalle   = []
    aciertos  = 0

    for i, pregunta in enumerate(PREGUNTAS, start=1):
        esperada = pregunta["intencion"]
        obtenida = clasificar(pregunta["pregunta"])

        matriz[esperada][obtenida] += 1
        acierto = obtenida == esperada
        aciertos += int(acierto)

        detalle.append({
            "id":       pregunta["id"],
            "pregunta": pregunta["pregunta"],
            "esperada": esperada,
            "obtenida": obtenida,
            "acierto":  acierto,
        })

        marca = "ok " if acierto else "MAL"
        print(f"  [{i:2d}/{len(PREGUNTAS)}] {marca} {pregunta['id']:9s} "
              f"{esperada:22s} -> {obtenida}")

        time.sleep(PAUSA_ENTRE_PREGUNTAS)

    usar_modelo_chat(anterior)

    return {
        "modelo":    MODELOS[nombre_corto],
        "aciertos":  aciertos,
        "total":     len(PREGUNTAS),
        "exactitud": aciertos / len(PREGUNTAS),
        "matriz":    matriz,
        "detalle":   detalle,
    }


def _abreviar(intencion: str) -> str:
    """Nombre corto de una intención, para que la matriz quepa a lo ancho."""
    return {
        "conversacion":          "conv",
        "pregunta_libre":        "libre",
        "recomendacion_geo":     "geo",
        "planificar_itinerario": "itin",
        "error":                 "err",
    }[intencion]


def imprimir_matriz(resultado: dict) -> None:
    """Muestra la matriz de confusión y la precisión por intención."""
    matriz    = resultado["matriz"]
    etiquetas = list(INTENCIONES) + ["error"]

    print("\n  Matriz de confusión (filas = esperada, columnas = obtenida)")
    print("  " + " " * 24 + "".join(f"{_abreviar(e):>7s}" for e in etiquetas))

    for esperada in INTENCIONES:
        fila = "".join(f"{matriz[esperada][o]:7d}" for o in etiquetas)
        print(f"  {esperada:24s}{fila}")

    print("\n  Por intención:")
    for intencion in INTENCIONES:
        total    = sum(matriz[intencion].values())
        acertadas = matriz[intencion][intencion]

        # Precisión: de todas las que el router mandó a este nodo, cuántas
        # tenían que ir. Es la que dice si un nodo recibe trabajo que no le
        # toca, que es lo que estropea la respuesta del turista.
        enviadas = sum(matriz[otra][intencion] for otra in INTENCIONES)
        precision = acertadas / enviadas if enviadas else 0.0
        cobertura = acertadas / total if total else 0.0

        print(f"    {intencion:24s} cobertura {cobertura:.2f} "
              f"({acertadas}/{total})   precisión {precision:.2f}")

    print(f"\n  Exactitud global: {resultado['exactitud']:.3f} "
          f"({resultado['aciertos']}/{resultado['total']})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Precisión de enrutado del router.")
    parser.add_argument(
        "--modelos",
        nargs  = "+",
        default= ["apertus"],
        choices= list(MODELOS),
        help   = "Modelos a evaluar (por defecto, solo apertus).",
    )
    argumentos = parser.parse_args()

    logging.basicConfig(level=logging.WARNING)

    resultados = {}
    for nombre in argumentos.modelos:
        resultado = evaluar_modelo(nombre)
        imprimir_matriz(resultado)
        resultados[nombre] = resultado

    CARPETA_RESULTADOS.mkdir(parents=True, exist_ok=True)
    marca   = datetime.now().strftime("%Y%m%d_%H%M")
    destino = CARPETA_RESULTADOS / f"router_{marca}.json"
    destino.write_text(
        json.dumps(resultados, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\nResultados guardados en {destino}")


if __name__ == "__main__":
    main()
