'''import undetected_chromedriver as uc
import time
import random
import json
import re
import sys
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
    driver = uc.Chrome(version_main=145, options=options)
    return driver

def normalizar_nombre(nombre):
    if not nombre: return ""
    n = nombre.lower()
    n = re.sub(r'^(restaurante|bar|hostal|mesón|taberna|cafetería|asador)\s+', '', n)
    n = re.sub(r'[^\w\s]', '', n)
    return n.strip()

def extraer_detalles_tripadvisor(driver, nombre_buscar):
    try:
        print(f"   --- Buscando '{nombre_buscar}' vía Google... ---")
        
        # 1. Buscamos en Google para obtener el enlace directo de TripAdvisor
        # Esto evita el firewall de búsqueda interna de TripAdvisor
        query = f"site:tripadvisor.es {nombre_buscar} Jaen"
        google_url = f"https://www.google.com/search?q={query.replace(' ', '+')}"
        
        driver.get(google_url)
        time.sleep(random.uniform(4, 6))

        # Aceptar cookies de Google si aparecen
        try:
            boton_google = driver.find_element(By.XPATH, "//button[contains(., 'Aceptar todo')]")
            boton_google.click()
            time.sleep(2)
        except: pass

        # 2. Hacer clic en el primer resultado de TripAdvisor
        # Buscamos el enlace que contenga 'tripadvisor.es/Restaurant_Review'
        enlaces_google = driver.find_elements(By.TAG_NAME, "a")
        link_final = None
        for a in enlaces_google:
            href = a.get_attribute("href")
            if href and "tripadvisor.es/Restaurant_Review" in href:
                link_final = href
                break
        
        if not link_final:
            print(f"   [!] No se encontró perfil de TripAdvisor para {nombre_buscar}")
            return None

        # 3. Navegamos al perfil directo (TripAdvisor suele permitir esto sin bloqueos)
        driver.get(link_final)
        time.sleep(random.uniform(5, 7))

        # --- Extracción de datos (Lógica anterior) ---
        html_source = driver.page_source
        lat = re.search(r'"latitude":(-?\d+\.\d+)', html_source).group(1)
        lon = re.search(r'"longitude":(-?\d+\.\d+)', html_source).group(1)
        
        datos = {
            "nombre": nombre_buscar,
            "url": link_final,
            "coordenadas": {"latitud": float(lat), "longitud": float(lon)},
            "puntuacion": "N/A",
            "direccion": "N/A",
            "caracteristicas": []
        }
        
        try:
            # Puntuación
            datos["puntuacion"] = driver.find_element(By.CSS_SELECTOR, "div.qymjm div.biGQs").text.strip()
            # Dirección
            datos["direccion"] = driver.find_element(By.CSS_SELECTOR, "div.BRRST.P div.biGQs._P.ezezH").text.strip()
            # Características
            items_feat = driver.find_elements(By.CSS_SELECTOR, "div.rREKL div.biGQs, div.mkkkS div.biGQs")
            datos["caracteristicas"] = list(set([it.text.strip() for it in items_feat if it.text.strip() and it.text.strip() != "Características"]))
        except: pass

        return datos

    except Exception as e:
        print(f"   [!] Error enriqueciendo '{nombre_buscar}': {e}")
        return None

def ejecutar_conciliacion_datos():
    driver = iniciar_navegador()
    
    # 1. Cargar JSON local
    try:
        with open('restaurantes_jaen.json', 'r', encoding='utf-8') as f:
            restaurantes_totales = json.load(f)
            nombres_locales = {normalizar_nombre(r['nombre']) for r in restaurantes_totales}
    except FileNotFoundError:
        restaurantes_totales = []
        nombres_locales = set()

    try:
        # 2. Navegar a la web institucional (Página actual)
        url_inst = "https://www.andalucia.org/es/lugares-para-visitar/jaen/donde-comer/?bounds=false&view=grid&sort=qualityScore&filter_place_level_3%5B0%5D=37871" 
        driver.get(url_inst)
        
        print("\n--- PASO 1: Análisis de la página actual ---")
        input("Acepta las cookies y pulsa ENTER cuando estés en la página que quieres procesar...")
        
        elementos = driver.find_elements(By.CSS_SELECTOR, "a.title.truncate")
        candidatos_nuevos = []
        
        for el in elementos:
            nombre = el.text.strip()
            if nombre and normalizar_nombre(nombre) not in nombres_locales:
                candidatos_nuevos.append(nombre)
        
        print(f"Se han detectado {len(candidatos_nuevos)} restaurantes nuevos para añadir.")

        # 3. PASO 2: Para cada nuevo, buscar en TripAdvisor y guardar
        for nombre in candidatos_nuevos:
            resultado = extraer_detalles_tripadvisor(driver, nombre)
            if resultado:
                restaurantes_totales.append(resultado)
                # Guardado incremental para no perder datos si falla
                with open('restaurantes_jaen.json', 'w', encoding='utf-8') as f:
                    json.dump(restaurantes_totales, f, ensure_ascii=False, indent=4)
                print(f" [+] Añadido con éxito: {nombre}")
            
            time.sleep(random.uniform(3, 5))

        print("\n--- PROCESO FINALIZADO ---")
        print(f"Total de restaurantes en tu JSON ahora: {len(restaurantes_totales)}")

    finally:
        driver.quit()

if __name__ == "__main__":
    ejecutar_conciliacion_datos()'''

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

def normalizar_nombre(nombre):
    """Lógica para comparar nombres y evitar duplicados"""
    if not nombre: return ""
    n = nombre.lower()
    n = re.sub(r'^(restaurante|bar|hostal|mesón|taberna|cafetería|asador)\s+', '', n)
    n = re.sub(r'[^\w\s]', '', n)
    return n.strip()

# --- TU FUNCIÓN ORIGINAL (SIN MODIFICAR LÓGICA) ---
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
            datos["telefono"] = enlace_tel.get_attribute("href").replace("tel:", "").strip()
        except: pass

        # características
        try:
            try:
                boton_ver_mas = WebDriverWait(driver, 5).until(
                    EC.element_to_be_clickable((By.XPATH, "//span[contains(text(), 'Ver todas las funciones')]"))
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

        print(f" > [TRIPADVISOR] Datos extraídos de: {datos['nombre']}")
        return datos
    except Exception as e:
        return None

# --- NUEVA FUNCIÓN PARA BUSCAR EN GOOGLE Y EVITAR BLOQUEOS ---
def buscar_en_google_y_extraer(driver, nombre_restaurante):
    try:
        print(f"   [BUSCANDO] {nombre_restaurante} en Google...")
        query = f"site:tripadvisor.es {nombre_restaurante} Jaen"
        driver.get(f"https://www.google.com/search?q={query.replace(' ', '+')}")
        time.sleep(random.uniform(3, 5))

        # Aceptar cookies de Google si aparecen
        try:
            driver.find_element(By.XPATH, "//button[contains(., 'Aceptar todo')]").click()
        except: pass

        # Buscar el primer link de TripAdvisor
        enlaces = driver.find_elements(By.TAG_NAME, "a")
        url_trip = None
        for a in enlaces:
            href = a.get_attribute("href")
            if href and "tripadvisor.es/Restaurant_Review" in href:
                url_trip = href
                break
        
        if url_trip:
            return extraer_detalles_restaurante(driver, url_trip)
        else:
            print(f"   [!] No se encontró perfil para {nombre_restaurante}")
            return None
    except Exception as e:
        print(f"   [!] Error en búsqueda Google: {e}")
        return None

# --- FLUJO PRINCIPAL ASISTIDO ---
def ejecutar_sistema_completo():
    driver = iniciar_navegador()
    
    # 1. Cargar base de datos actual
    archivo_json = 'restaurantes_jaen.json'
    try:
        with open(archivo_json, 'r', encoding='utf-8') as f:
            base_datos = json.load(f)
            nombres_existentes = {normalizar_nombre(r['nombre']) for r in base_datos}
    except FileNotFoundError:
        base_datos = []
        nombres_existentes = set()

    try:
        # 2. Navegar a la web institucional
        url_inst = "https://www.andalucia.org/es/lugares-para-visitar/jaen/donde-comer/?bounds=false&view=grid&sort=qualityScore&filter_place_level_3%5B0%5D=37871"
        driver.get(url_inst)
        
        print("\n=== MODO ASISTIDO ACTIVADO ===")
        print("1. Acepta las cookies en el navegador.")
        print("2. Sitúate en la página de la web que quieras scrappear.")
        print("3. Pulsa ENTER para extraer los nuevos y buscarlos en TripAdvisor.")
        print("4. Escribe 'FIN' para cerrar el programa.\n")

        while True:
            comando = input("ENTER para procesar página actual / 'FIN' para salir: ").strip().upper()
            if comando == "FIN": break

            # Localizar restaurantes en la página actual (web institucional)
            items_web = driver.find_elements(By.CSS_SELECTOR, "a.title.truncate")
            nuevos_encontrados = []

            for item in items_web:
                nombre_web = item.text.strip()
                if nombre_web and normalizar_nombre(nombre_web) not in nombres_existentes:
                    nuevos_encontrados.append(nombre_web)

            print(f"--- Detectados {len(nuevos_encontrados)} nuevos establecimientos ---")

            for nombre in nuevos_encontrados:
                resultado = buscar_en_google_y_extraer(driver, nombre)
                if resultado:
                    base_datos.append(resultado)
                    nombres_existentes.add(normalizar_nombre(nombre))
                    # Guardado incremental
                    with open(archivo_json, 'w', encoding='utf-8') as f:
                        json.dump(base_datos, f, ensure_ascii=False, indent=4)
                    print(f"   [EXITO] {nombre} guardado en JSON.")
                
                # Volver a la web institucional para seguir el bucle si hay más
                driver.get(url_inst) 
                time.sleep(2)

            print("\n[Página procesada] Puedes cambiar de página en la web y pulsar ENTER otra vez.")

    finally:
        driver.quit()

if __name__ == "__main__":
    ejecutar_sistema_completo()