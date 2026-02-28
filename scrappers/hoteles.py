import undetected_chromedriver as uc
import time
import random
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
import sys

# --- SOLUCIÓN AL ERROR [WinError 6] ---
def patch_undetected_chromedriver():
    """Parche para evitar el error de WinError 6 en Windows al cerrar el driver"""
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
# ---------------------------------------

def iniciar_navegador():
    options = uc.ChromeOptions()
    # Importante: No uses la versión 144 a menos que sea la exacta de tu Chrome. 
    # Deja que uc la detecte automáticamente.
    driver = uc.Chrome(options=options)
    return driver

# Tu lógica de navegación sigue aquí...

def scrape_hoteles_jaen():
    driver = iniciar_navegador()
    try:
        url = "https://www.tripadvisor.es/SmartDeals-g315916-Jaen_Province_of_Jaen_Andalucia-Hotel-Deals.html"
        driver.get(url)
        
        # Espera aleatoria para simular comportamiento humano
        time.sleep(random.uniform(7.0, 10.0))
        
        # Aceptar cookies si aparece el banner (ajustar selector si cambia)
        try:
            btn_cookies = WebDriverWait(driver, 10).until(
                EC.element_to_be_clickable((By.ID, "onetrust-accept-btn-handler"))
            )
            btn_cookies.click()
            print("Cookies aceptadas.")
        except:
            print("No se encontró banner de cookies.")

        # Lógica de scroll para cargar contenido dinámico
        driver.execute_script("window.scrollTo(0, document.body.scrollHeight/2);")
        time.sleep(2)

        # Captura de datos (Ejemplo: Nombres de hoteles)
        # Nota: TripAdvisor cambia clases frecuentemente. Usar selectores menos volátiles.
        hoteles = driver.find_elements(By.CSS_SELECTOR, "div.listing_title")
        for hotel in hoteles:
            print(f"Encontrado: {hotel.text}")

    except Exception as e:
        print(f"Error durante el scraping: {e}")
    finally:
        # Usamos quit() de forma segura
        time.sleep(5)
        driver.quit()

if __name__ == "__main__":
    scrape_hoteles_jaen()