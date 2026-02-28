import requests
from requests import get
from bs4 import BeautifulSoup
import re
import metercsv


url = "https://www.mochileandoporelmundo.com/que-ver-y-hacer-en-jaen-y-provincia/"
results = requests.get(url)

soup = BeautifulSoup(results.text, "html.parser")

h2_elements = soup.find_all('h2')
h2_titulos = []

for h2 in h2_elements:
    texto = h2.get_text(strip=True)
    match = re.match(r'^(\d+\.)\s*(.*)', texto) # Para encontrar un h2 que empiece por un digito numerico

    if match:
        titulos_sin_numeros = match.group(2) 
        h2_titulos.append(titulos_sin_numeros)

descripciones = []
horarios = []

for h2 in h2_elements:
    texto = h2.get_text(strip=True)
    match = re.match(r'^(\d+\.)\s*(.*)', texto)

    if match:
        descripcion = []
        horario = None
        siguiente = h2.find_next_sibling()

        while siguiente and siguiente.name != 'h2':
            if siguiente.name == 'p':
                descripcion.append(siguiente.get_text(strip=True))
                em_tag = siguiente.find('em')

                if em_tag:
                    horario = em_tag.get_text(strip=True)
            siguiente = siguiente.find_next_sibling()
        
        descripciones.append(" ".join(descripcion))
        horarios.append(horario if horario else "No disponible")

metercsv.metercsv(h2_titulos, descripciones, horarios)