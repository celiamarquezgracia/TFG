'''import json
import random

def cargar_datos():
    with open('hoteles_jaen.json', 'r', encoding='utf-8') as f:
        hoteles = json.load(f)
    with open('restaurantes_jaen.json', 'r', encoding='utf-8') as f:
        restaurantes = json.load(f)
    with open('lugares.json', 'r', encoding='utf-8') as f:
        lugares = json.load(f)
    return hoteles, restaurantes, lugares

ROLES = [
    "Estudiante de la UJA (presupuesto bajo, busca ofertas y tapas)",
    "Estudiante Erasmus (busca fiesta, pubs, música y WiFi)",
    "Investigador/Historiador (busca detalles de Vandelvira y arte renacentista)",
    "Familia con niños (busca tronas, canales infantiles y parking)",
    "Foodie Gastrónomo (busca Estrellas Michelin y el mejor AOVE)",
    "Senior/Jubilado (busca accesibilidad, ascensor y tranquilidad)"
]

def generar_muestra_equilibrada(hoteles, restaurantes, lugares, total=50):
    # 1. Aseguramos elementos críticos (por nombre o índice)
    imprescindibles = []
    for l in lugares:
        if "Catedral" in l['titulo'] or "Baños Árabes" in l['titulo'] or "San Ildefonso" in l['titulo']:
            imprescindibles.append(('lugar', l))
            
    # 2. Calculamos cuánto nos queda para completar las cuotas
    # Ejemplo: 20 lugares, 15 hoteles, 15 restaurantes
    cuota_lugares = random.sample([('lugar', l) for l in lugares if l not in [x[1] for x in imprescindibles]], 20 - len(imprescindibles))
    cuota_hoteles = random.sample([('hotel', h) for h in hoteles], 15)
    cuota_restaurantes = random.sample([('restaurante', r) for r in restaurantes], 15)
    
    return imprescindibles + cuota_lugares + cuota_hoteles + cuota_restaurantes

hoteles, restaurantes, lugares = cargar_datos()
# Guardar los prompts en un archivo para copiar y pegar
prompts = generar_muestra_equilibrada(hoteles, restaurantes, lugares)
with open('prompts_para_ia.txt', 'w', encoding='utf-8') as f:
    for p in prompts:
        f.write(p + "\n\n")

print("Archivo 'prompts_para_ia.txt' generado. ¡Ya puedes usarlos gratis en la IA!")'''

import json
import random

def cargar_datos():
    with open('hoteles_jaen.json', 'r', encoding='utf-8') as f:
        hoteles = json.load(f)
    with open('restaurantes_jaen.json', 'r', encoding='utf-8') as f:
        restaurantes = json.load(f)
    with open('lugares.json', 'r', encoding='utf-8') as f:
        lugares = json.load(f)
    return hoteles, restaurantes, lugares

ROLES = [
    "Estudiante de la UJA (presupuesto bajo, busca ofertas y tapas)",
    "Estudiante Erasmus (busca fiesta, pubs, música y WiFi)",
    "Investigador/Historiador (busca detalles de Vandelvira y arte renacentista)",
    "Familia con niños (busca tronas, canales infantiles y parking)",
    "Foodie Gastrónomo (busca Estrellas Michelin y el mejor AOVE)",
    "Senior/Jubilado (busca accesibilidad, ascensor y tranquilidad)"
]

def generar_muestra_equilibrada(hoteles, restaurantes, lugares):
    imprescindibles = []
    # Usamos una lista de "temas" ya cubiertos para no repetir monumentos
    temas_vistos = set() 

    # 1. Función para saber si un sitio ya está cubierto por su nombre
    def es_nuevo_tema(texto):
        texto = texto.lower()
        # Definimos palabras clave que representan el mismo sitio
        palabras_clave = ["catedral", "museo ibero", "arco de san lorenzo", "baños árabes", "villardompardo", "san ildefonso", "castillo", "santa catalina", "hotel juleca", "hotel europa"]
        for pc in palabras_clave:
            if pc in texto:
                if pc in temas_vistos:
                    return False # Ya tenemos algo de la catedral, baños, etc.
                temas_vistos.add(pc)
                return True
        return True # Si no es un sitio crítico, dejamos que pase (o podrías añadir más)

    # 2. Selección de Críticos (solo uno de cada tema)
    for l in lugares:
        titulo = l.get('titulo', "")
        if ("Catedral" in titulo or "Baños Árabes" in titulo or "San Ildefonso" in titulo):
            if es_nuevo_tema(titulo):
                imprescindibles.append(('lugar', l))

    # 3. Filtrar candidatos para que no repitan lo que ya hay en imprescindibles
    candidatos_lugares = [('lugar', l) for l in lugares if es_nuevo_tema(l.get('titulo', ""))]
    candidatos_hoteles = [('hotel', h) for h in hoteles if es_nuevo_tema(h.get('nombre', ""))]
    candidatos_restaurantes = [('restaurante', r) for r in restaurantes if es_nuevo_tema(r.get('nombre', ""))]

    # 4. Tomamos las muestras aleatorias para rellenar
    cuota_lugares = random.sample(candidatos_lugares, min(len(candidatos_lugares), 20 - len(imprescindibles)))
    cuota_hoteles = random.sample(candidatos_hoteles, min(len(candidatos_hoteles), 15))
    cuota_restaurantes = random.sample(candidatos_restaurantes, min(len(candidatos_restaurantes), 15))
    
    return imprescindibles + cuota_lugares + cuota_hoteles + cuota_restaurantes

# --- RESTO DEL SCRIPT (Igual que antes) ---
hoteles, restaurantes, lugares = cargar_datos()
muestra = generar_muestra_equilibrada(hoteles, restaurantes, lugares)

lista_lugares = []
lista_restaurantes = []
lista_hoteles = []

with open('prompts.txt', 'w', encoding='utf-8') as f:
    for tipo, dato in muestra:
        nombre = dato.get('titulo') or dato.get('nombre')

        if tipo == 'lugar': lista_lugares.append(nombre)
        elif tipo == 'restaurante': lista_restaurantes.append(nombre)
        else: lista_hoteles.append(nombre)

        rol = random.choice(ROLES)
        if tipo == 'lugar':
            contexto = f"Lugar: {nombre}. Descripción: {dato.get('descripcion')}"
        elif tipo == 'restaurante':
            contexto = f"Restaurante: {nombre}. Puntuación: {dato.get('puntuacion')}. Características: {dato.get('caracteristicas')}"
        else:
            contexto = f"Hotel: {nombre}. Servicios: {dato.get('servicios_propiedad')}. Descripción: {dato.get('descripcion')}"
        
        prompt_final = (
            f"### TAREA: Generar pregunta de evaluación RAG\n"
            f"### ROL: {rol}\n"
            f"### DOCUMENTO: {contexto[:900]}\n"
            f"### INSTRUCCIÓN: Crea una pregunta natural que este perfil haría para encontrar este sitio.\n"
            f"### FORMATO REQUERIDO: JSON {{\"pregunta\": \"...\", \"id_referencia\": \"{nombre}\"}}\n"
            f"---"
        )
        f.write(prompt_final + "\n")

print("\n" + "="*50)
print("SITIOS SELECCIONADOS PARA EL CONJUNTO DE EVALUACIÓN")
print("="*50)

print(f"\n📍 LUGARES Y MONUMENTOS ({len(lista_lugares)}):")
for item in lista_lugares: print(f"  - {item}")

print(f"\n🍴 RESTAURANTES ({len(lista_restaurantes)}):")
for item in lista_restaurantes: print(f"  - {item}")

print(f"\n🏨 HOTELES ({len(lista_hoteles)}):")
for item in lista_hoteles: print(f"  - {item}")

print("\n" + "="*50)
print("Archivo 'prompts.txt' generado correctamente.")