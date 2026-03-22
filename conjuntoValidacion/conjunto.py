import requests
import json
import os

def procesar_con_ollama():
    # Leer los prompts que generamos antes
    if not os.path.exists('prompts.txt'):
        print("Error: No encuentro el archivo de prompts.")
        return

    with open('prompts.txt', 'r', encoding='utf-8') as f:
        # Separamos por el divisor '---' que pusimos en el script anterior
        bloques = f.read().split('---')

    resultados_evaluacion = []
    url = "http://localhost:11434/api/generate"

    print(f"Iniciando procesamiento de {len(bloques)-1} prompts...")

    for i, bloque in enumerate(bloques):
        prompt = bloque.strip()
        if not prompt: continue

        payload = {
            "model": "qwen2.5:7b",
            "prompt": prompt + "\nRESPONDE SOLO EL JSON, SIN EXPLICACIONES.",
            "stream": False,
            "format": "json" # Esto fuerza a Qwen a devolver un JSON válido
        }

        try:
            response = requests.post(url, json=payload)
            response.raise_for_status()
            
            # Extraer el contenido de la respuesta
            contenido_raw = response.json().get('response', '{}')
            data_json = json.loads(contenido_raw)
            
            resultados_evaluacion.append(data_json)
            print(f"[{i+1}] Generada pregunta para: {data_json.get('id_referencia')}")

        except Exception as e:
            print(f"Error en bloque {i+1}: {e}")

    # Guardar el conjunto de validación final
    with open('conjunto_evaluacion_final.json', 'w', encoding='utf-8') as f:
        json.dump(resultados_evaluacion, f, ensure_ascii=False, indent=4)

    print("\n✅ ¡Hecho! Tu 'Golden Dataset' está en 'conjunto_evaluacion_final.json'")

if __name__ == "__main__":
    procesar_con_ollama()