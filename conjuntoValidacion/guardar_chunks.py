import json
import re

ARCHIVO_PROMPTS = "prompts.txt"
SALIDA_CHUNKS = "base_conocimiento_chunks.json"

def extraer_desde_prompts():
    try:
        print(f"Leyendo {ARCHIVO_PROMPTS}...")
        with open(ARCHIVO_PROMPTS, 'r', encoding='utf-8') as f:
            contenido_total = f.read()

        # 1. Separamos por el delimitador de bloques que usaste
        bloques = contenido_total.split("---")
        
        chunks_unicos = set()
        base_conocimiento = []
        
        prefijos_validos = ("Lugar:", "Hotel:", "Restaurante:")

        print(f"Procesando {len(bloques)} bloques de prompts...")

        for bloque in bloques:
            # 2. Usamos una expresión regular para extraer lo que hay después de DOCUMENTO:
            # Buscamos el texto que empieza en ### DOCUMENTO: y termina antes de ### INSTRUCCIÓN:
            match = re.search(r"### DOCUMENTO: (.*?)\n### INSTRUCCIÓN:", bloque, re.DOTALL)
            
            if match:
                chunk_texto = match.group(1).strip()
                
                # 3. Filtro de calidad (tus prefijos)
                if chunk_texto.startswith(prefijos_validos):
                    
                    # 4. Deduplicación: si no lo hemos visto, lo guardamos
                    if chunk_texto not in chunks_unicos:
                        chunks_unicos.add(chunk_texto)
                        base_conocimiento.append({
                            "id": len(base_conocimiento) + 1,
                            "contenido": chunk_texto
                        })

        # 5. Guardar el resultado
        with open(SALIDA_CHUNKS, 'w', encoding='utf-8') as f:
            json.dump(base_conocimiento, f, ensure_ascii=False, indent=4)

        print(f"\n--- ÉXITO ---")
        print(f"Chunks únicos rescatados: {len(base_conocimiento)}")
        print(f"Archivo generado: {SALIDA_CHUNKS}")

    except FileNotFoundError:
        print(f"Error: No se encuentra el archivo {ARCHIVO_PROMPTS}")
    except Exception as e:
        print(f"Error inesperado: {e}")

if __name__ == "__main__":
    extraer_desde_prompts()