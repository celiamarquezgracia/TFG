import json

ENTRADA = "conjunto_evaluacion_final.json"
SALIDA = "base_conocimiento_chunks.json"

def extraer_chunks_puro():
    try:
        with open(ENTRADA, 'r', encoding='utf-8') as f:
            datos = json.load(f)
        
        chunks_finales = []
        
        # Salto estricto de 4 en 4
        for i in range(0, len(datos), 4):
            grupo = datos[i : i + 4]
            
            # Filtramos solo los que tengan la clave 'chunk'
            candidatos = [str(item['chunk']) for item in grupo if 'chunk' in item and item['chunk']]
            
            if candidatos:
                # Nos quedamos con el más largo del grupo de 4
                mejor_chunk = max(candidatos, key=len)
                chunks_finales.append({
                    "id": i // 4 + 1,
                    "contenido": mejor_chunk
                })

        with open(SALIDA, 'w', encoding='utf-8') as f:
            json.dump(chunks_finales, f, ensure_ascii=False, indent=4)

        print(f"Completado: {len(chunks_finales)} chunks guardados.")

    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    extraer_chunks_puro()