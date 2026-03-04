import pandas as pd
import os
import json
import time
from geopy.geocoders import Nominatim
import re

def guardar_json(lugares):
    with open('lugares.json', "w", encoding="utf-8") as f:
        json.dump(lugares, f, ensure_ascii=False, indent=4)

def csvtoJSON(csv):  
    if os.path.exists(csv):
        df = pd.read_excel(csv)

        lugares = []

        for _, row in df.iterrows():
            datos = {
            "titulo": row["Título"],
            "descripcion": row["Descripción"],
            "horario": row["Horario"],
            "coordenadas": {
                "latitud": None,
                "longitud": None
                }
            }

            lugares.append(datos)
        guardar_json(lugares)
        print("JSON generado correctamente.")
        return lugares
    else:
        print("El archivo no existe.")
        return None
    
def limpiar_titulo(titulo):
    titulo_limpio = re.sub(r'\ben\b.*', '', titulo, flags=re.IGNORECASE).strip()
    return titulo_limpio

def get_coordinates(json1):
    geolocator = Nominatim(user_agent="tfg")
    for lugar in json1:
        try:
            lugar["titulo"] = limpiar_titulo(lugar["titulo"])
            location = geolocator.geocode(lugar["titulo"] + ", Jaén, España")

            if location:
                lugar["coordenadas"]["latitud"] = location.latitude
                lugar["coordenadas"]["longitud"] = location.longitude

                print(f"Coordenadas añadidas correctamente en {lugar['titulo']}")
            else:
                print(f"No se han encontrado las coordenadas de {lugar['titulo']}")
            time.sleep(1)
        except Exception as e:
            print("Error:", e)

    guardar_json(json1)


entry_file = 'C:\\Users\\celia\\OneDrive\\Escritorio\\Universidad\\TFG\\Implementación\\TFG\\scrappers\\lugares_jaen.xlsx'
json1 = csvtoJSON(entry_file)
get_coordinates(json1)

# usar pln para eliminar verbos ya que algunas coordenadas no las encuentra por eso mismo, 
# juntar la informacion con el mismo titulo en un solo  item