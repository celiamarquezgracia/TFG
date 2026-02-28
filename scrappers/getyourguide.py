from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.common.by import By
from webdriver_manager.chrome import ChromeDriverManager
from bs4 import BeautifulSoup
import time
import metercsvACTIVIDADES

# Para usar en Chrome
driver = webdriver.Chrome(service=Service(ChromeDriverManager().install()))

url = "https://www.getyourguide.es/-l2875/?cmp=bing&ad_id=77859371634689&adgroup_id=1245747322277491&bid_match_type=bp&campaign_id=710125167&device=c&feed_item_id=&keyword=things+to+do+in+jaen+spain&loc_interest_ms=164731&loc_physical_ms=140918&match_type=p&msclkid=da9d47e57697167b6d3f20cdedf4ad99&network=o&partner_id=CD951&target_id=kwd-77859592756699%3Aaud-806416215&utm_adgroup=lc%3D2875%3Ajaen%7Cfn%3Df3%7Cci%3D937%3Athings+to+do&utm_campaign=dc%3D21%3Aes%7Clc%3D2875%3Ajaen%7Cct%3Dcore%7Cln%3D29%3Aen%7Ctc%3Dall&utm_keyword=things+to+do+in+jaen+spain&utm_medium=paid_search&utm_query=qu%C3%A9+hacer+en+ja%C3%A9n+en+5+d%C3%ADas&utm_source=bing&visitor-id=255F7AFB27C440E2AB674E986B6FB9E7&locale_autoredirect_optout=true"  # Asegúrate de poner la URL correcta aquí

# Abrir la página con Selenium
driver.get(url)

# Esperar unos segundos para que el contenido se cargue
time.sleep(3)

ver_mas_button = driver.find_element(By.XPATH, "//span[text()='Ver más']")
ver_mas_button.click()

time.sleep(3)

html = driver.page_source

# Cerrar el navegador
driver.quit()

soup = BeautifulSoup(html, 'html.parser')

actividades = soup.find_all('article', class_='vertical-activity-card')

titulos = []
precios = []
enlaces = []

# Extraer información de cada actividad
for actividad in actividades:
    titulo = actividad.find('h3', class_='vertical-activity-card__title')
    precio = actividad.find('span', class_='activity-price__text-price')
    enlace = actividad.find('a', href=True)

    # Asegurarse de que se han encontrado los elementos
    if titulo and precio and enlace:
        texto_titulo = titulo.get_text(strip=True)
        texto_precio = precio.get_text(strip=True)
        url_enlace = enlace['href']
        
        titulos.append(texto_titulo)
        precios.append(texto_precio)
        enlaces.append('https://www.getyourguide.es/' + url_enlace)
        
metercsvACTIVIDADES.metercsv(titulos, precios, enlaces)