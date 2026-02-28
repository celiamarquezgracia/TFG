import requests
from requests import get
from bs4 import BeautifulSoup
import re
import metercsv

url = "https://www.xn--elmesondespeaperros-63b.es/41-cosas-que-hacer-en-jaen/"

results = requests.get(url)

soup = BeautifulSoup(results.text, "html.parser")

h3_elements = soup.find_all('h3')
h3_titulos = []

for h3 in h3_elements:
    texto = h3.get_text(strip=True)
    match = re.match(r'^(\d+\.)\s*(.*)', texto) # Para encontrar un h2 que empiece por un digito numerico

    if match:
        titulos_sin_numeros = match.group(2) 
        h3_titulos.append(titulos_sin_numeros)

descripciones = []
horarios = []

for h3 in h3_elements:
    texto = h3.get_text(strip=True)
    match = re.match(r'^(\d+\.)\s*(.*)', texto)

    if match:
        descripcion = []
        horario = None
        siguiente = h3.find_next_sibling()

        while siguiente and siguiente.name != 'h3':
            if siguiente.name == 'p':
                texto_p = siguiente.get_text(strip=True)
                descripcion.append(texto_p)

                if re.search(r'\b(horario|entradas|precios)\b', texto_p, re.IGNORECASE):
                    horario = texto_p
            siguiente = siguiente.find_next_sibling()
        
        descripciones.append(" ".join(descripcion))
        horarios.append(horario if horario else "No disponible")

metercsv.metercsv(h3_titulos, descripciones, horarios)