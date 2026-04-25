import json
import asyncio
import os
import math
from dotenv import load_dotenv
from openai import AsyncOpenAI
from ragas.llms import llm_factory
from ragas.metrics.collections import ContextPrecisionWithReference, ContextRecall

load_dotenv()

async def ejecutar_evaluacion():
    archivo_input = 'conjunto_evaluacion_final.json'
    if not os.path.exists(archivo_input):
        print("Error: No se encuentra el JSON.")
        return

    with open(archivo_input, 'r', encoding='utf-8') as f:
        dataset = json.load(f)

    jueces = [
        { 
            "nombre": "Apertus",
            "modelo": "15 - Apertus-8B-Instruct-2509 - A new swiss model from September 2025",
            "base_url": os.getenv('URL_ALEMANIA'),
            "api_key": os.getenv('TOKEN')
        },
        {
            "nombre": "GPT",
            "modelo": "1 - GPT-OSS-120b - an open model released by OpenAI in August 2025",
            "base_url": os.getenv('URL_ALEMANIA'),
            "api_key": os.getenv('TOKEN')
            },
        {
            "nombre": "Gemma",
            "modelo": "gemma-4-E4B-it",
            "base_url": os.getenv('URL_UJA'),
            "api_key": os.getenv('TOKEN_UJA')
            }, 
    ] #"gpt-oss:20b-cloud" "llama3.2:3b" "mistral:7b" 
    
    for juez in jueces:
        print(f"Evaluando con el Juez: {juez['nombre']}")
        client = AsyncOpenAI(
            base_url=juez["base_url"],
            api_key=juez["api_key"], # anterior token anulado
            timeout=300.0 
        )

        evaluador_llm = llm_factory(juez["modelo"], client=client)
        context_precision = ContextPrecisionWithReference(llm=evaluador_llm)
        context_recall = ContextRecall(llm=evaluador_llm)

        resultados = []
        for i, item in enumerate(dataset):
            pregunta = item.get('pregunta')
            ground_truth = item.get('chunk')
            
            try:
                precision_result = await context_precision.ascore(
                    user_input=str(pregunta),
                    reference=str(ground_truth),
                    retrieved_contexts=[str(ground_truth)]
                )

                recall_result = await context_recall.ascore(
                    user_input=str(pregunta),
                    reference=str(ground_truth),
                    retrieved_contexts=[str(ground_truth)]
                )

                razon_p = getattr(precision_result, 'reason', "Sin explicación")
                razon_r = getattr(recall_result, 'reason', "Sin explicación")

                print(f"[{i+1}/{len(dataset)}] Precision: {precision_result.value:.8f} | Recall: {recall_result.value:.8f}")

                resultados.append({
                    "id": i + 1,
                    "pregunta": pregunta,
                    "precision": precision_result.value,
                    "recall": recall_result.value,
                    "razonamiento_precision": razon_p,
                    "razonamiento_recall": razon_r
                })
                
            except Exception as e:
                print(f"Error en muestra {i+1}: {e}")
                resultados.append({
                    "id": i + 1,
                    "pregunta": pregunta,
                    "precision": None,
                    "recall": None,
                    "error_log": str(e)
                })

            await asyncio.sleep(1.0)

        nombre_limpio = juez["nombre"].strip().replace(" ", "_")
        nombre_archivo = f"reporte_{nombre_limpio}.json"

        p_vals = [r['precision'] for r in resultados if isinstance(r['precision'], (int, float)) and not math.isnan(r['precision'])]
        r_vals = [r['recall'] for r in resultados if isinstance(r['recall'], (int, float)) and not math.isnan(r['recall'])]

        reporte_final = {
            "metadatos": {
                "juez": juez["modelo"],
                "fecha": "2026-04-14",
                "total_muestras": len(resultados),
                "exitosas": len(p_vals)
            },
            "promedios": {
                "precision_media": sum(p_vals) / len(p_vals) if p_vals else 0,
                "recall_media": sum(r_vals) / len(r_vals) if r_vals else 0
            },
            "detalles": resultados
        }

        with open(nombre_archivo, 'w', encoding='utf-8') as f:
            json.dump(reporte_final, f, indent=4, ensure_ascii=False)
        print(f"Archivo guardado: {nombre_archivo} \n")

if __name__ == "__main__":
    asyncio.run(ejecutar_evaluacion())