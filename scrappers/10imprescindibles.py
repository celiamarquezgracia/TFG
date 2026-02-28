import requests
from requests import get
from bs4 import BeautifulSoup
import re
import metercsv

url = "https://guias-viajar.com/turismo-espana/visitar-andalucia/jaen-que-ver-hacer/#Gastronomia-en-Jaen-que-comer-y-donde"

results = requests.get(url)

soup = BeautifulSoup(results.text, "html.parser")

h2_elements = [h2 for h2 in soup.find_all('h2') if h2.find('span', attrs={'id': True})]
h2_titulos = []

h3_elements = [h3 for h3 in soup.find_all('h3') if h3.find('span', attrs={'id': True})]
h3_titulos = []

for h2 in h2_elements:
    texto = h2.get_text(strip=True)
    h2_titulos.append(texto)

descripciones_h2 = []
horarios_h2 = []

for h2 in h2_elements:
    texto = h2.get_text(strip=True)

    descripcion_h2 = []
    horario_h2 = []
    siguiente = h2.find_next_sibling()

    while siguiente and siguiente.name != 'h2':
        if siguiente.name == 'p':
            texto_p = siguiente.get_text(strip=True)
            descripcion_h2.append(texto_p)

            if re.search(r'\b(horario|gratuita|precio)\b', texto_p, re.IGNORECASE):
                horario_h2.append(texto_p)

        elif siguiente.name == 'ul':  # Buscar dentro de listas <ul>
            for li in siguiente.find_all('li'):
                texto_li = li.get_text(strip=True)
                if re.search(r'\b(horario|entrada|precio)\b', texto_li, re.IGNORECASE):
                    horario_h2.append(texto_li)  # Guardar si se encuentra en una lista
        siguiente = siguiente.find_next_sibling()
        
    descripciones_h2.append(" ".join(descripcion_h2))
    horarios_h2.append(" ".join(horario_h2) if horario_h2 else "No disponible")

metercsv.metercsv(h2_titulos, descripciones_h2, horarios_h2)