"""
evaluacion/evaluar_sistema.py
==============================
El sistema multiagente frente a un RAG de un solo paso, con dos modelos.

EL DISEÑO 2x2
--------------
Cuatro combinaciones: {Apertus-8B, GPT-OSS-120b} x {RAG ingenuo, multiagente}.
No es un ranking de modelos —un modelo de 120B le gana a uno de 8B y eso no
defiende ninguna arquitectura—, sino una variable de control. La pregunta que
responde el cuadro es cuánto pone la arquitectura y cuánto el modelo: si el
multiagente con Apertus se acerca al RAG ingenuo con el modelo grande, el
andamiaje está haciendo un trabajo que, si no, habría que pagar en tamaño de
modelo.

LO QUE SE ESPERA, DICHO ANTES DE MEDIR
---------------------------------------
  - 'pregunta_libre': empate. El nodo `knowledge` ES búsqueda vectorial con un
    prompt delante, así que ahí las dos arquitecturas hacen lo mismo y hay que
    reportarlo como empate, no disimularlo.
  - 'recomendacion_geo': ventaja del multiagente en distancia. La búsqueda
    vectorial ordena por parecido semántico y no sabe qué está cerca de qué.
  - 'planificar_itinerario': ventaja del multiagente en validez estructural.
    Un RAG de un paso no tiene esquema de salida ni validador.

Las conversacionales no entran aquí: lo único que había que medirles es que el
router no las escale, y de eso se ocupa `evaluar_router`.

MÉTRICAS
---------
Todas automáticas, de `evaluacion.metricas`. Ninguna necesita un juez.

USO
----
    ./.venv310/Scripts/python.exe -m evaluacion.evaluar_sistema
    ./.venv310/Scripts/python.exe -m evaluacion.evaluar_sistema --modelos apertus grande
    ./.venv310/Scripts/python.exe -m evaluacion.evaluar_sistema --intenciones recomendacion_geo
"""

import argparse
import json
import logging
import time
from datetime import datetime
from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage

from agents.graph import app as grafo
from agents.state import estado_inicial
from config import modelo_chat, usar_modelo_chat
from evaluacion import baseline_rag, metricas
from evaluacion.evaluar_router import (
    CARPETA_RESULTADOS,
    ESPERAS_TRAS_429,
    MODELOS,
    PAUSA_ENTRE_PREGUNTAS,
)
from evaluacion.preguntas import preguntas_de
from services.limpieza_texto import extraer_nombre_entidad
from services.motor_busqueda_geo import normalizar_nombre_entidad

logger = logging.getLogger(__name__)

ARQUITECTURAS: tuple[str, ...] = ("baseline", "multiagente")

# Las tres intenciones que se comparan. La conversacional se queda fuera a
# propósito (ver la cabecera del módulo).
INTENCIONES_COMPARADAS: tuple[str, ...] = (
    "pregunta_libre",
    "recomendacion_geo",
    "planificar_itinerario",
)


# ---------------------------------------------------------------------------
# Ejecución de un turno
# ---------------------------------------------------------------------------

def _ultima_respuesta(mensajes: list) -> str:
    """Devuelve el texto del último mensaje del asistente."""
    for mensaje in reversed(mensajes or []):
        if isinstance(mensaje, AIMessage):
            return mensaje.content or ""
    return ""


def turno_multiagente(pregunta: str) -> dict:
    """
    Ejecuta el grafo completo para una pregunta.

    Parámetros
    ----------
    pregunta : str
        Mensaje del turista. Cada pregunta arranca una conversación nueva, sin
        historial: se está midiendo la pregunta, no el hilo.

    Retorna
    -------
    dict
        {'respuesta', 'contexto', 'itinerario', 'correcciones', 'intencion',
        'latencia', 'error'}.
    """
    inicio = time.time()
    estado = estado_inicial()
    estado["messages"] = [HumanMessage(content=pregunta)]

    try:
        final = grafo.invoke(estado)
    except Exception as exc:
        logger.error("[Multiagente] Fallo en '%s': %s", pregunta[:40], exc)
        return {
            "respuesta":    "",
            "contexto":     [],
            "itinerario":   {},
            "correcciones": [],
            "intencion":    "",
            "latencia":     time.time() - inicio,
            "error":        str(exc),
        }

    return {
        "respuesta":    _ultima_respuesta(final.get("messages")),
        "contexto":     final.get("contexto_recuperado") or [],
        "itinerario":   (final.get("itinerario_actual") or {}).get("dias") or {},
        "correcciones": final.get("correcciones_validador") or [],
        "intencion":    final.get("intencion_detectada", ""),
        "latencia":     time.time() - inicio,
        "error":        None,
    }


def ejecutar_con_espera(ejecutar, pregunta: str) -> dict:
    """
    Repite el turno cuando el servidor contesta que hay demasiadas peticiones.

    El 429 no dice nada de la arquitectura que se está midiendo: dice que se le
    ha pedido demasiado seguido. Contarlo como turno fallido falsea la
    comparación, y en la primera tanda se llevó por delante veinte turnos del
    término de comparación, que al ser más rápido agota antes el cupo.

    Parámetros
    ----------
    ejecutar : callable
        `turno_multiagente` o `turno_baseline`.
    pregunta : str
        Mensaje del turista.

    Retorna
    -------
    dict
        El turno. Si el limitador sigue activo tras todas las esperas, el
        último intento, con su error.
    """
    turno = ejecutar(pregunta)

    for espera in ESPERAS_TRAS_429:
        if "429" not in str(turno.get("error") or ""):
            return turno

        logger.warning("[Evaluación] Limitador de ráfagas. Esperando %d s.", espera)
        print(f"      (429: se repite el turno en {espera} s)", flush=True)
        time.sleep(espera)
        turno = ejecutar(pregunta)

    return turno


def turno_baseline(pregunta: str) -> dict:
    """Ejecuta el RAG de un solo paso y devuelve el turno en el mismo formato."""
    salida = baseline_rag.responder(pregunta)
    return {
        "respuesta":    salida["respuesta"],
        "contexto":     salida["chunks"],
        "itinerario":   {},          # no lo produce: se saca del texto al medir
        "correcciones": [],          # no tiene validador
        "intencion":    "",          # no clasifica
        "latencia":     salida["latencia"],
        "error":        salida["error"],
    }


# ---------------------------------------------------------------------------
# Medición de un turno
# ---------------------------------------------------------------------------

def _entidades_del_contexto(chunks: list[str]) -> set[str]:
    """Claves canónicas de las entidades de las que salen los chunks."""
    claves = set()
    for chunk in chunks:
        nombre = extraer_nombre_entidad(chunk)
        if nombre:
            claves.add(normalizar_nombre_entidad(nombre))
    return claves


def medir(pregunta: dict, turno: dict) -> dict:
    """
    Aplica a un turno las métricas que corresponden a su intención.

    Parámetros
    ----------
    pregunta : dict
        Entrada del conjunto, con su intención y sus campos de apoyo.
    turno : dict
        Salida de `turno_multiagente` o `turno_baseline`.

    Retorna
    -------
    dict
        Métricas del turno. Las que no aplican a esa intención no aparecen.
    """
    respuesta = turno["respuesta"]
    medida: dict = {
        "id":       pregunta["id"],
        "latencia": round(turno["latencia"], 2),
        "error":    turno["error"],
        "caracteres": len(respuesta),
    }

    if turno["error"] or not respuesta:
        return medida

    fuera = metricas.menciones_fuera_de_la_base(respuesta)
    medida["menciones"]        = fuera["total"]
    medida["menciones_fuera"]  = fuera["fuera"]
    medida["tasa_fuera"]       = fuera["tasa"]
    medida["nombres_fuera"]    = fuera["nombres_fuera"]

    if pregunta["intencion"] == "pregunta_libre":
        # Acierto de RECUPERACIÓN, no de redacción: ¿está entre los chunks
        # recuperados la entidad de la que salió la pregunta? Es lo que puede
        # medirse sin juez, y es donde se espera el empate entre arquitecturas.
        esperadas = {
            normalizar_nombre_entidad(n)
            for n in pregunta.get("entidades_esperadas", [])
        }
        recuperadas = _entidades_del_contexto(turno["contexto"])
        medida["acierto_recuperacion"] = bool(esperadas & recuperadas)
        medida["entidades_recuperadas"] = len(recuperadas)

    elif pregunta["intencion"] == "recomendacion_geo":
        referencia = metricas.localizar_entidad(pregunta["referencia"])
        if referencia is None or referencia["lat"] is None:
            medida["error"] = f"referencia sin coordenadas: {pregunta['referencia']}"
            return medida

        # El sitio de referencia no cuenta: nombrarlo no es recomendar nada.
        clave_referencia = {normalizar_nombre_entidad(referencia["nombre"])}

        distancia = metricas.distancia_a_la_referencia(
            respuesta, referencia["lat"], referencia["lon"],
            excluir=clave_referencia,
        )
        medida["distancia_media_km"] = (
            round(distancia["media_km"], 3) if distancia["media_km"] is not None else None
        )
        medida["distancia_maxima_km"] = (
            round(distancia["maxima_km"], 3) if distancia["maxima_km"] is not None else None
        )
        medida["sitios_localizados"] = distancia["localizadas"]

        # ¿Devuelve la clase de sitio que se le pidió? Un "dónde como" que
        # conteste con monumentos ha entendido la zona pero no la petición.
        tipo_pedido = pregunta["tipo_esperado"]
        tipos = [
            entidad["tipo"]
            for mencion in metricas.extraer_menciones(respuesta)
            if (entidad := metricas.localizar_entidad(mencion)) is not None
            and normalizar_nombre_entidad(entidad["nombre"]) not in clave_referencia
        ]
        medida["aciertos_de_tipo"] = sum(1 for t in tipos if t == tipo_pedido)
        medida["entidades_tipadas"] = len(tipos)

    elif pregunta["intencion"] == "planificar_itinerario":
        # El multiagente entrega el plan estructurado; del baseline hay que
        # reconstruirlo del texto. Las comprobaciones son las mismas.
        dias = turno["itinerario"] or metricas.parsear_plan_de_texto(respuesta)
        estructura = metricas.validez_estructural(dias, pregunta["dias_esperados"])
        medida.update({f"est_{k}": v for k, v in estructura.items()})
        medida["correcciones_validador"] = len(turno["correcciones"])

        # Las paradas inventadas se cuentan sobre el plan, no sobre el texto:
        # el sistema completo devuelve el itinerario en el panel y su mensaje
        # es un resumen de dos líneas, así que contar menciones en la
        # respuesta compararía dos cosas distintas.
        sin_respaldo = [
            parada["nombre"]
            for paradas in dias.values()
            for parada in paradas
            if metricas.localizar_entidad(parada["nombre"]) is None
        ]
        medida["paradas_fuera"]  = len(sin_respaldo)
        medida["nombres_fuera"] = sin_respaldo

    return medida


# ---------------------------------------------------------------------------
# Recorrido completo
# ---------------------------------------------------------------------------

def evaluar(modelos: list[str], intenciones: list[str]) -> dict:
    """
    Recorre el 2x2 y devuelve todas las medidas.

    Parámetros
    ----------
    modelos : list[str]
        Claves de `MODELOS`.
    intenciones : list[str]
        Intenciones a evaluar.

    Retorna
    -------
    dict
        {modelo: {arquitectura: {intencion: [medidas]}}}.
    """
    resultados: dict = {}

    for nombre_modelo in modelos:
        anterior = usar_modelo_chat(MODELOS[nombre_modelo])
        resultados[nombre_modelo] = {}
        print(f"\n{'=' * 74}\nMODELO: {nombre_modelo} — {modelo_chat()}\n{'=' * 74}")

        for arquitectura in ARQUITECTURAS:
            ejecutar = turno_multiagente if arquitectura == "multiagente" else turno_baseline
            resultados[nombre_modelo][arquitectura] = {}
            print(f"\n-- Arquitectura: {arquitectura}")

            for intencion in intenciones:
                preguntas = preguntas_de(intencion)
                medidas   = []

                for i, pregunta in enumerate(preguntas, start=1):
                    turno  = ejecutar_con_espera(ejecutar, pregunta["pregunta"])
                    medida = medir(pregunta, turno)
                    medidas.append(medida)

                    marca = "ERROR" if medida.get("error") else f"{medida['latencia']:5.1f}s"
                    print(f"   [{intencion[:12]:12s} {i:2d}/{len(preguntas)}] "
                          f"{pregunta['id']:9s} {marca}", flush=True)

                    time.sleep(PAUSA_ENTRE_PREGUNTAS)

                resultados[nombre_modelo][arquitectura][intencion] = medidas

        usar_modelo_chat(anterior)

    return resultados


# ---------------------------------------------------------------------------
# Resumen
# ---------------------------------------------------------------------------

def _media(valores: list) -> float | None:
    """Media de los valores que no son None. None si no queda ninguno."""
    limpios = [v for v in valores if v is not None]
    return sum(limpios) / len(limpios) if limpios else None


def _formatear(valor, decimales: int = 2) -> str:
    """Número con decimales fijos, o un guion si no hay dato."""
    return "—" if valor is None else f"{valor:.{decimales}f}"


def resumir(resultados: dict, intenciones: list[str]) -> None:
    """Imprime el cuadro comparativo, una tabla por intención."""
    for intencion in intenciones:
        print(f"\n{'=' * 74}\n{intencion.upper()}\n{'=' * 74}")

        if intencion == "pregunta_libre":
            cabecera = f"{'modelo/arquitectura':28s}{'acierto rec.':>14s}{'menc. fuera':>13s}{'latencia':>10s}"
        elif intencion == "recomendacion_geo":
            # 'preguntas' es sobre cuántas de las diez se ha podido medir la
            # distancia. Si una respuesta no nombra ningún sitio situable, no
            # entra en la media, y sin esta columna una media buenísima podría
            # estar calculada sobre dos preguntas.
            cabecera = (f"{'modelo/arquitectura':28s}{'dist. media':>14s}{'preguntas':>11s}"
                        f"{'aciertos tipo':>15s}{'menc. fuera':>13s}{'latencia':>10s}")
        else:
            cabecera = f"{'modelo/arquitectura':28s}{'validez':>10s}{'días ok':>10s}{'existen':>10s}{'correcc.':>10s}{'latencia':>10s}"

        print(cabecera)
        print("-" * len(cabecera))

        for modelo, por_arquitectura in resultados.items():
            for arquitectura, por_intencion in por_arquitectura.items():
                medidas = por_intencion.get(intencion, [])
                if not medidas:
                    continue

                etiqueta = f"{modelo} / {arquitectura}"
                latencia = _media([m["latencia"] for m in medidas])
                fuera    = _media([m.get("tasa_fuera") for m in medidas])

                if intencion == "pregunta_libre":
                    acierto = _media([
                        float(m["acierto_recuperacion"])
                        for m in medidas if "acierto_recuperacion" in m
                    ])
                    print(f"{etiqueta:28s}{_formatear(acierto):>14s}"
                          f"{_formatear(fuera):>13s}{_formatear(latencia, 1):>10s}")

                elif intencion == "recomendacion_geo":
                    valores   = [m.get("distancia_media_km") for m in medidas]
                    distancia = _media(valores)
                    medibles  = f"{sum(1 for v in valores if v is not None)}/{len(medidas)}"
                    tipados   = sum(m.get("entidades_tipadas", 0) for m in medidas)
                    aciertos  = sum(m.get("aciertos_de_tipo", 0) for m in medidas)
                    ratio     = aciertos / tipados if tipados else None
                    print(f"{etiqueta:28s}{_formatear(distancia, 3):>14s}{medibles:>11s}"
                          f"{_formatear(ratio):>15s}{_formatear(fuera):>13s}"
                          f"{_formatear(latencia, 1):>10s}")

                else:
                    validez  = _media([m.get("est_puntuacion") for m in medidas])
                    dias_ok  = _media([
                        float(m["est_dias_correctos"])
                        for m in medidas if "est_dias_correctos" in m
                    ])
                    existen  = _media([
                        float(m["est_paradas_existen"])
                        for m in medidas if "est_paradas_existen" in m
                    ])
                    correcciones = _media([
                        m.get("correcciones_validador") for m in medidas
                    ])
                    print(f"{etiqueta:28s}{_formatear(validez):>10s}"
                          f"{_formatear(dias_ok):>10s}{_formatear(existen):>10s}"
                          f"{_formatear(correcciones, 1):>10s}"
                          f"{_formatear(latencia, 1):>10s}")

    # Los errores se cuentan aparte: un turno que no llegó a responder no es
    # una respuesta mala, y promediarlo con las demás falsearía las medias.
    print(f"\n{'=' * 74}\nTURNOS CON ERROR\n{'=' * 74}")
    for modelo, por_arquitectura in resultados.items():
        for arquitectura, por_intencion in por_arquitectura.items():
            fallidos = [
                m["id"]
                for medidas in por_intencion.values()
                for m in medidas if m.get("error")
            ]
            total = sum(len(v) for v in por_intencion.values())
            print(f"  {modelo} / {arquitectura:12s} {len(fallidos):2d}/{total}"
                  + (f"   {', '.join(fallidos)}" if fallidos else ""))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compara el sistema multiagente con un RAG de un solo paso.",
    )
    parser.add_argument("--modelos", nargs="+", default=["apertus"], choices=list(MODELOS))
    parser.add_argument(
        "--intenciones",
        nargs   = "+",
        default = list(INTENCIONES_COMPARADAS),
        choices = list(INTENCIONES_COMPARADAS),
    )
    argumentos = parser.parse_args()

    logging.basicConfig(level=logging.WARNING)

    resultados = evaluar(argumentos.modelos, argumentos.intenciones)
    resumir(resultados, argumentos.intenciones)

    CARPETA_RESULTADOS.mkdir(parents=True, exist_ok=True)
    marca   = datetime.now().strftime("%Y%m%d_%H%M")
    destino = CARPETA_RESULTADOS / f"sistema_{marca}.json"
    destino.write_text(
        json.dumps(resultados, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\nResultados guardados en {destino}")


if __name__ == "__main__":
    main()
