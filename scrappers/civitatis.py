from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.common.by import By
from webdriver_manager.chrome import ChromeDriverManager
from bs4 import BeautifulSoup
import time
import metercsvACTIVIDADES
import json
import os
import pandas as pd

# Para usar en Chrome
driver = webdriver.Chrome(service=Service(ChromeDriverManager().install()))

url = "https://www.civitatis.com/es/jaen?aid=104&cmp=es_ES_Nonbrand&cmpint=_Destinos_JaenEspana_RSA&gclid=11e7f36125301006a90d9449ba90b9d6&gclsrc=3p.ds&&tc_alt=101942&n_okw=tours%20jaen_p__c_1233653059460008&msclkid=11e7f36125301006a90d9449ba90b9d6&utm_source=bing&utm_medium=cpc&utm_campaign=es_ES_Espa%C3%B1a_Destinos%20Secundarios&utm_term=tours%20jaen&utm_content=es_ES_Ja%C3%A9n%20Espa%C3%B1a_Destinos_Tours"
# Abrir la página con Selenium
driver.get(url)

# Esperar unos segundos para que el contenido se cargue
time.sleep(3)

html = driver.page_source

# Cerrar el navegador
driver.quit()

soup = BeautifulSoup(html, 'html.parser')

actividades = soup.find_all('div', class_='comfort-card__content')

titulos = []
precios = []
enlaces = []
descripciones = []
duraciones = []

for actividad in actividades:
    titulo = actividad.find('h2', class_='comfort-card__title')
    precio = actividad.find('span', class_='comfort-card__price__text')
    descripcion = actividad.find('div', class_='comfort-card__text l-list-card__text')
    duracion = actividad.find('span', class_='comfort-card__feature _duration has-tip top _processed')
    enlace = actividad.find_parent('a', href=True)

    if titulo and precio and enlace and descripcion and duracion:
        texto_titulo = titulo.get_text(strip=True)
        texto_precio = precio.get_text(strip=True)
        texto_descripcion = descripcion.get_text(strip=True)
        texto_duracion = duracion.get_text(strip=True)
        url_enlace = enlace['href']

        titulos.append(texto_titulo)
        precios.append(texto_precio)
        enlaces.append("https://www.civitatis.com" + url_enlace)
        duraciones.append(texto_duracion)
        descripciones.append(texto_descripcion)

#metercsvACTIVIDADES.metercsv(titulos, precios, enlaces, descripciones, duraciones)

def guardar_json(lugares):
    with open('lugares.json', "w", encoding="utf-8") as f:
        json.dump(lugares, f, ensure_ascii=False, indent=4)

def csvtoJSON(csv):  
    if os.path.exists(csv):
        df = pd.read_excel(csv)

        lugares = []

        for _, row in df.iterrows():
            datos = {
            "titulo": row["Actividades"],
            "descripcion": row["Descripcion"],
            "precio": row["Precio"],
            "duracion": row["Duracion"],
            "enlace": row["Enlace"]
            }

            lugares.append(datos)
        guardar_json(lugares)
        print("JSON generado correctamente.")
        return lugares
    else:
        print("El archivo no existe.")
        return None
    
entry_file = 'C:\\Users\\celia\\OneDrive\\Escritorio\\Universidad\\TFG\\Implementación\\TFG\\scrappers\\actividades_jaen.xlsx'
json1 = csvtoJSON(entry_file)