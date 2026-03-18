import pandas as pd
import os

def metercsv(actividades, precio, enlace, descripcion, duracion):
    if len(actividades) == len(precio):
        df_nuevos = pd.DataFrame({
            'Actividades': actividades,
            'Descripcion': descripcion,
            'Precio': precio,
            'Duracion': duracion,
            'Enlace': enlace
        })

        output_file = 'C:\\Users\\celia\\OneDrive\\Escritorio\\Universidad\\TFG\\Implementación\\TFG\\scrappers\\actividades_jaen.xlsx'


        if os.path.exists(output_file):
            df_existente = pd.read_excel(output_file)

            # Concatenar df y eliminar los duplicados (comparando titulo y descripcion)
            df_final = pd.concat([df_existente, df_nuevos]).drop_duplicates(subset=['Actividades', 'Precio'], keep='first')
        else:
            df_final = df_nuevos  


        df_final.to_excel(output_file, index=False)

        print(f"Los datos se han actualizado en {output_file}")

    else:
        print("Error: La cantidad de actividades y precio no coincide.")
        print(f"Actividades encontradas: {len(actividades)}")
        print(f"Precios encontradas: {len(precio)}")