import undetected_chromedriver as uc
import time
import random
import json
import sys
import re
from selenium.webdriver.common.by import By

def patch_undetected_chromedriver():
    if sys.platform == "win32":
        from undetected_chromedriver import Chrome
        old_del = Chrome.__del__
        def new_del(self):
            try:
                old_del(self)
            except OSError:
                pass
        Chrome.__del__ = new_del

patch_undetected_chromedriver()

def iniciar_navegador():
    options = uc.ChromeOptions()
    driver = uc.Chrome(version_main=145, options=options)
    return driver

def extraer_detalles_hotel(driver, url_hotel):
    driver.get(url_hotel)
    time.sleep(random.uniform(6.0, 8.0))
    
    datos = {
        "url": url_hotel,
        "nombre": "N/A",
        "coordenadas": {"latitud": None, "longitud": None},
        "puntuacion": "N/A",
        "categoria": " ",
        "descripcion": "N/A",
        "idiomas": [],
        "servicios_propiedad": [],
        "servicios_habitacion": [],
        "tipos_habitacion": [],
        "parking": "No especificado"
    }
    
    try:
        datos["nombre"] = driver.find_element(By.ID, "HEADING").text.strip()
        
        try:
            html_source = driver.page_source
            latitud = re.search(r'"latitude":(-?\d+\.\d+)', html_source).group(1)
            longitud = re.search(r'"longitude":(-?\d+\.\d+)', html_source).group(1)
            datos["coordenadas"] = {"latitud": float(latitud), "longitud": float(longitud)}
        except:
            datos["coordenadas"] = "N/A"

        try:
            datos["descripcion"] = driver.find_element(By.CSS_SELECTOR, "div.fIrGe._T").text.strip()
        except: pass

        try:
            datos["puntuacion"] = driver.find_element(By.CSS_SELECTOR, "div.SrOyz").text.strip()
        except: pass

        '''try:
            datos["categoria"] = driver.find_element(By.CSS_SELECTOR, "svg[data-automation='bubbleRatingImage'] title").get_attribute("innerHTML")
        except: pass'''

        items_amenity = driver.find_elements(By.CSS_SELECTOR, "div[data-test-target='amenity_text']")
        
        for item in items_amenity:
            txt = item.text.strip()
            txt_L = txt.lower()
            
            if any(x in txt_L for x in ["aparcamiento", "parking", "garaje"]):
                datos["parking"] = txt
            
            padre_seccion = item.find_element(By.XPATH, "./ancestor::div[@class='NyCeO e fHcZS']/div[1]").text.lower()
            
            if "propiedad" in padre_seccion:
                datos["servicios_propiedad"].append(txt)
            elif "habitación" in padre_seccion:
                datos["servicios_habitacion"].append(txt)
            elif "tipos" in padre_seccion:
                datos["tipos_habitacion"].append(txt)

        try:
            idiomas_txt = driver.find_element(By.XPATH, "//div[contains(text(), 'Idiomas que se hablan')]/parent::div/following-sibling::div").text
            datos["idiomas"] = [i.strip() for i in idiomas_txt.split(',')]
        except: pass

        print(f"  > [JAÉN] Procesado: {datos['nombre']}")
        return datos
    except Exception as e:
        return None

def ejecutar_scraping_jaen_puro():
    driver = iniciar_navegador()
    hoteles_jaen = []
    
    try:
        url_lista = "https://www.tripadvisor.es/SmartDeals-g315916-Jaen_Province_of_Jaen_Andalucia-Hotel-Deals.html"
        driver.get(url_lista)
        time.sleep(10)

        for _ in range(4):
            driver.execute_script("window.scrollBy(0, 1000);")
            time.sleep(2)

        enlaces = driver.find_elements(By.CSS_SELECTOR, "a[href*='/Hotel_Review-']")
        
        urls_validas = []
        for e in enlaces:
            href = e.get_attribute('href')
            if href and ("g187528" in href or "g315916" in href):
                urls_validas.append(href.split('#')[0])
        
        urls_unicas = list(set(urls_validas))
        print(f"Se han detectado {len(urls_unicas)} hoteles genuinos de Jaén.")

        for url in urls_unicas:
            resultado = extraer_detalles_hotel(driver, url)
            if resultado:
                hoteles_jaen.append(resultado)
                with open('hoteles_jaen_burbujas.json', 'w', encoding='utf-8') as f:
                    json.dump(hoteles_jaen, f, ensure_ascii=False, indent=4)
            time.sleep(random.uniform(2, 4))

    finally:
        driver.quit()

if __name__ == "__main__":
    ejecutar_scraping_jaen_puro()