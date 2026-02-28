import requests
from requests import get
from bs4 import BeautifulSoup
import re
import metercsv

url = "https://www.conociendoespana.com/que-ver-en-jaen/#:~:text=En%20esta%20gu%C3%ADa%2C%20te%20invitamos%20a%20conocer%20las,el%20cautivador%20Parque%20Natural%20de%20Sierra%20de%20Cazorla."


# Realizar la solicitud
results = requests.get(url)
soup = BeautifulSoup(results.text, "html.parser")

# Encontrar todos los h2 con id
h2_elements = soup.find_all('h2', attrs={'id': True})

# Listas para almacenar los datos
h2_titulos = []
descripciones = []
horarios = []

# Extraer datos
for h2 in h2_elements:
    texto = h2.get_text(strip=True)
    match = re.match(r'^(\d+\.)\s*(.*)', texto)  # Títulos con números
    
    if match:
        titulo = match.group(2)
        descripcion = []
        horario = None
        siguiente = h2.find_next_sibling()

        while siguiente and siguiente.name != 'h2':
            if siguiente.name == 'p':
                texto_p = siguiente.get_text(strip=True)
                descripcion.append(texto_p)

                if re.search(r'\b(horario|entrada|precio)\b', texto_p, re.IGNORECASE):
                    horario = texto_p
            siguiente = siguiente.find_next_sibling()
        
        descripcion_final = " ".join(descripcion).strip()
        if not descripcion_final:
            descripcion_final = "No disponible"

        h2_titulos.append(titulo)
        descripciones.append(descripcion_final)
        horarios.append(horario if horario else "No disponible")

metercsv.metercsv(h2_titulos, descripciones, horarios)