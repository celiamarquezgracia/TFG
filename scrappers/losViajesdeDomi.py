import requests
from requests import get
from bs4 import BeautifulSoup
import re
import metercsv

url = "https://losviajesdedomi.com/que-ver-en-jaen/"

results = requests.get(url)

soup = BeautifulSoup(results.text, "html.parser")

h3_elements = [h3 for h3 in soup.find_all('h3') if h3.find('span', attrs={'id': True})]
h3_titulos = []

for h3 in h3_elements:
    texto = h3.get_text(strip=True)
    h3_titulos.append(texto)

descripciones = []
horarios = []

for h3 in h3_elements:
    texto = h3.get_text(strip=True)

    descripcion = []
    horario = []
    siguiente = h3.find_next_sibling()

    while siguiente and siguiente.name != 'h3':
        if siguiente.name == 'p':
            texto_p = siguiente.get_text(strip=True)
            descripcion.append(texto_p)

            if re.search(r'\b(horario|entrada|precio)\b', texto_p, re.IGNORECASE):
                horario.append(texto_p)

        elif siguiente.name == 'ul':  # Buscar dentro de listas <ul>
            for li in siguiente.find_all('li'):
                texto_li = li.get_text(strip=True)
                if re.search(r'\b(horario|entrada|precio)\b', texto_li, re.IGNORECASE):
                    horario.append(texto_li)  # Guardar si se encuentra en una lista
        siguiente = siguiente.find_next_sibling()
        
    descripciones.append(" ".join(descripcion))
    horarios.append(" ".join(horario) if horario else "No disponible")

metercsv.metercsv(h3_titulos, descripciones, horarios)