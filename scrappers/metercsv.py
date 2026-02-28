import pandas as pd
import os

def metercsv(titulos, descripciones, horarios):
    if len(titulos) == len(descripciones):
        df_nuevos = pd.DataFrame({
            'Título': titulos,
            'Descripción': descripciones,
            'Horario': horarios
        })

        output_file = 'C:\Users\celia\OneDrive\Escritorio\Universidad\TFG\Implementación\scrappers\lugares_jaen.xlsx'


        if os.path.exists(output_file):
            df_existente = pd.read_excel(output_file)

            # Concatenar df y eliminar los duplicados (comparando titulo y descripcion)
            df_final = pd.concat([df_existente, df_nuevos]).drop_duplicates(subset=['Título', 'Descripción'], keep='first')
        else:
            df_final = df_nuevos  


        df_final.to_excel(output_file, index=False)

        print(f"Los datos se han actualizado en {output_file}")

    else:
        print("Error: La cantidad de títulos y descripciones no coincide.")
        print(f"Títulos encontrados: {len(titulos)}")
        print(f"Descripciones encontradas: {len(descripciones)}")