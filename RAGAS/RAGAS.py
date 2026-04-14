import json
import asyncio
import os
from openai import AsyncOpenAI
from ragas.llms import llm_factory
from ragas.metrics.collections import ContextPrecisionWithReference, ContextRecall

async def ejecutar_evaluacion():
    archivo_input = 'conjunto_evaluacion_final.json'
    if not os.path.exists(archivo_input):
        print("Error: No se encuentra el JSON.")
        return

    with open(archivo_input, 'r', encoding='utf-8') as f:
        dataset = json.load(f)

    jueces = ["15 - Apertus-8B-Instruct-2509 - A new swiss model from September 2025", 
              "1 - GPT-OSS-120b - an open model released by OpenAI in August 2025"] #"gpt-oss:20b-cloud", "llama3.2:3b", "mistral:7b", 
    
    for modelo_juez in jueces:
        print(f"⚖️ Evaluando con el Juez: {modelo_juez}...")
        # Timeout muy largo y cliente simple
        client = AsyncOpenAI(
            base_url="https://api.helmholtz-blablador.fz-juelich.de/v1",
            api_key="glpat-xK63O4YWPthC8_W9mfTX6W86MQp1OnBydAk.01.0z0uutb1l"
        )

        evaluador_llm = llm_factory(modelo_juez, client=client)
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
                    retrieved_contexts=[str(ground_truth), "Dato de relleno."]
                )

                recall_result = await context_recall.ascore(
                    user_input=str(pregunta),
                    retrieved_contexts=[str(ground_truth)], ### NUEVO ###
                    reference=str(ground_truth) ### NUEVO ###
                )

                print(f"[{i+1}/{len(dataset)}] Precision: {precision_result.value:.8f} | Recall: {recall_result.value:.8f}")
                
                resultados.append({
                    "id": i + 1,
                    "pregunta": pregunta,
                    "precision": precision_result.value,
                    "recall": recall_result.value
                })
                
            except Exception as e:
                print(f"❌ Error en muestra {i+1}: {e}")

            await asyncio.sleep(1.5)

        nombre_limpio = modelo_juez.split('-')[1].strip().replace(" ", "_")
        nombre_archivo = f"reporte_{nombre_limpio}.json"

        reporte_final = {
            "metadatos": {
                "juez": modelo_juez,
                "fecha": "2026-04-14",
                "total_muestras": len(resultados)
            },
            "promedios": {
                "precision_media": sum(r['precision'] for r in resultados) / len(resultados) if resultados else 0,
                "recall_media": sum(r['recall'] for r in resultados) / len(resultados) if resultados else 0
            },
            "detalles": resultados
        }

        with open(nombre_archivo, 'w', encoding='utf-8') as f:
            json.dump(reporte_final, f, indent=4, ensure_ascii=False)

if __name__ == "__main__":
    asyncio.run(ejecutar_evaluacion())