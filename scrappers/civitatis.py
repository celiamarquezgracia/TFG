from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.common.by import By
from webdriver_manager.chrome import ChromeDriverManager
from bs4 import BeautifulSoup
import time
import metercsvACTIVIDADES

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

for actividad in actividades:
    titulo = actividad.find('h2', class_='comfort-card__title')
    precio = actividad.find('span', class_='comfort-card__price__text')
    enlace = actividad.find_parent('a', href=True)

    if titulo and precio and enlace:
        texto_titulo = titulo.get_text(strip=True)
        texto_precio = precio.get_text(strip=True)
        url_enlace = enlace['href']

        titulos.append(texto_titulo)
        precios.append(texto_precio)
        enlaces.append("https://www.civitatis.com" + url_enlace)

metercsvACTIVIDADES.metercsv(titulos, precios, enlaces)