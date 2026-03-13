import undetected_chromedriver as uc
import time
import random
import json
import sys
import re
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC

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
    options.add_argument("--start-maximized")
    # Versión de Chrome 145 según tu sistema
    driver = uc.Chrome(version_main=145, options=options) 
    return driver

def extraer_detalles_restaurante(driver, url_restaurante):
    try:
        driver.get(url_restaurante)
        time.sleep(random.uniform(5.0, 7.0))
        
        datos = {
            "url": url_restaurante,
            "nombre": "N/A",
            "coordenadas": {"latitud": None, "longitud": None},
            "puntuacion": "N/A",
            "rango_precio": "N/A",
            "direccion": "N/A",
            "telefono": "N/A",
            "caracteristicas": []
        }
        
        # nombre
        try:
            datos["nombre"] = driver.find_element(By.TAG_NAME, "h1").text.strip()
        except: pass

        # coordenadas
        try:
            html_source = driver.page_source
            lat = re.search(r'"latitude":(-?\d+\.\d+)', html_source).group(1)
            lon = re.search(r'"longitude":(-?\d+\.\d+)', html_source).group(1)
            datos["coordenadas"] = {"latitud": float(lat), "longitud": float(lon)}
        except: pass

        # direccion
        try:
            selector_ubi = "div.BRRST.P div.biGQs._P.ezezH"
            datos["direccion"] = driver.find_element(By.CSS_SELECTOR, selector_ubi).text.strip()
        except: pass

        # puntuacion
        try:
            datos["puntuacion"] = driver.find_element(By.CSS_SELECTOR, "div.qymjm div.biGQs").text.strip()
        except: pass

        # rango de precio
        try:
            selector_precio = "span.bTeln a span.biGQs"
            elementos_precio = driver.find_elements(By.CSS_SELECTOR, selector_precio)
            for el in elementos_precio:
                texto = el.text.strip()
                if "$" in texto or "€" in texto:
                    datos["rango_precio"] = texto
                    break
        except: pass

        # teléfono
        try:
            enlace_tel = driver.find_element(By.XPATH, "//a[contains(@href, 'tel:')]")
            # Extraemos el atributo href y quitamos el prefijo 'tel:'
            datos["telefono"] = enlace_tel.get_attribute("href").replace("tel:", "").strip()
        except: pass

        # características
        try:
            try:
                boton_ver_mas = WebDriverWait(driver, 5).until(
                    EC.element_to_be_clickable((By.XPATH, "//span[contains(text(), 'Ver todas las características')]"))
                )
                driver.execute_script("arguments[0].click();", boton_ver_mas)
                time.sleep(2)
            except:
                pass 

            tags_caracteristicas = driver.find_elements(By.CSS_SELECTOR, "div.SsyvB, div.iPiKu div.biGQs")
            for tag in tags_caracteristicas:
                texto = tag.text.strip()
                if texto and texto.upper() not in ["TIPOS DE COMIDA", "PRECIO", "CARACTERÍSTICAS"] and texto not in datos["caracteristicas"]:
                    datos["caracteristicas"].append(texto)

        except Exception as e:
            print(f"Aviso en características: {e}")
        except: pass

        print(f" > [JAÉN] Procesado: {datos['nombre']}")
        return datos
    except Exception as e:
        return None

def ejecutar_scraping_restaurantes_puro():
    driver = iniciar_navegador()
    restaurantes_finales = []
    
    try:
        url_lista = "https://www.tripadvisor.com.mx/Restaurants-g315916-Jaen_Province_of_Jaen_Andalucia.html"
        driver.get(url_lista)
        print("Cargando lista de restaurantes de Jaén...")
        time.sleep(8) 

        for i in range(3):
            driver.execute_script("window.scrollBy(0, 1500);")
            time.sleep(3)

        enlaces = driver.find_elements(By.XPATH, "//a[contains(@href, 'Restaurant_Review-g315916')]")
        urls_validas = list(set([e.get_attribute('href').split('?')[0] for e in enlaces if e.get_attribute('href')]))
        
        print(f"Detectados {len(urls_validas)} restaurantes.")

        for url in urls_validas:
            resultado = extraer_detalles_restaurante(driver, url)
            if resultado:
                restaurantes_finales.append(resultado)
                with open('restaurantes_jaen_datos.json', 'w', encoding='utf-8') as f:
                    json.dump(restaurantes_finales, f, ensure_ascii=False, indent=4)
            time.sleep(random.uniform(2, 4))

    except Exception as e:
        print(f"Error: {e}")
    finally:
        driver.quit()

if __name__ == "__main__":
    ejecutar_scraping_restaurantes_puro()