import json
import random
from langchain_text_splitters import RecursiveCharacterTextSplitter

def cargar_datos():
    with open('hoteles_jaen.json', 'r', encoding='utf-8') as f:
        hoteles = json.load(f)
    with open('restaurantes_jaen.json', 'r', encoding='utf-8') as f:
        restaurantes = json.load(f)
    with open('lugares.json', 'r', encoding='utf-8') as f:
        lugares = json.load(f)
    return hoteles, restaurantes, lugares

ROLES = [
    "Estudiante de la UJA",
    "Estudiante Erasmus",
    "Investigador/Historiador",
    "Familia con niños",
    "Foodie Gastrónomo",
    "Senior/Jubilado",
    "Turista extranjero"
]

def generar_muestra(hoteles, restaurantes, lugares):
    candidatos_lugares = [('lugar', l) for l in lugares]
    candidatos_hoteles = [('hotel', h) for h in hoteles]
    candidatos_restaurantes = [('restaurante', r) for r in restaurantes]

    return candidatos_lugares + candidatos_hoteles + candidatos_restaurantes

hoteles, restaurantes, lugares = cargar_datos()
muestra = generar_muestra(hoteles, restaurantes, lugares)

with open('prompts.txt', 'w', encoding='utf-8') as f:
    for tipo, dato in muestra:
        nombre = dato.get('titulo') or dato.get('nombre')
        chunks = []
    
        # LUGARES   
        if tipo == 'lugar':
            descripcion = dato.get('descripcion', "")
            if len(descripcion) > 900:
                text_splitter = RecursiveCharacterTextSplitter(
                    chunk_size=600, # max characters per chunk
                    chunk_overlap=60, # overlap between chunks
                    separators=["\n\n", "\n", ". ", " ", ""], # measure length by characters
                    is_separator_regex=False
                )
                fragmentos_descripcion = text_splitter.split_text(descripcion)
                for frag in fragmentos_descripcion:
                    chunks.append(f"Lugar: {nombre}. Descripción: {frag}")
            else:
                chunks.append(f"Lugar: {nombre}. Descripción: {descripcion}")

            if dato.get('horario'):
                chunks.append(f"Lugar: {nombre}. Horario: {dato.get('horario')}")
            if dato.get('coordenadas'):
                chunks.append(f"Lugar: {nombre}. Coordenadas: {dato.get('coordenadas')}")
            if dato.get('duracion'):
                chunks.append(f"Lugar: {nombre}. Duracion de la visita: {dato.get('duracion')}")

        # RESTAURANTES
        elif tipo == 'restaurante':
            chunks.append(f"Restaurante: {nombre}. Puntuación: {dato.get('puntuacion')}. Rango de precio: {dato.get('rango_precio')}")
            chunks.append(f"Restaurante: {nombre}. Características: {dato.get('caracteristicas')}")
            chunks.append(f"Restaurante: {nombre}. Dirección: {dato.get('direccion')}. Teléfono: {dato.get('telefono')}. Coordenadas: {dato.get('coordenadas')}")

        # HOTELES
        elif tipo == 'hotel':
            chunks.append(f"Lugar: {nombre}. Coordenadas: {dato.get('coordenadas')}")
            chunks.append(f"Lugar: {nombre}. Puntuación: {dato.get('puntuacion')}. Categoria: {dato.get('categoria')}. Descripción: {dato.get('descripcion')} Idiomas: {dato.get('idiomas')}")
            chunks.append(f"Lugar: {nombre}. Detalles de habitación: {dato.get('servicios_habitacion')}. Tipos disponibles: {dato.get('tipos_habitacion')}")
            chunks.append(f"Hotel: {nombre}. Servicios: {dato.get('servicios_propiedad')}. Disponibilidad de parking: {dato.get('parking')}")

        
        for chunk in chunks:
            roles = random.sample(ROLES, 4)
            for rol in roles:
                prompt_final = (
                    f"### TAREA: Generar pregunta de evaluación RAG\n"
                    f"### ROL: {rol}\n"
                    f"### DOCUMENTO: {chunk}\n"
                    f"### INSTRUCCIÓN: Crea una pregunta natural que este perfil haría para encontrar este sitio.\n"
                    f"### FORMATO REQUERIDO: JSON {{\"pregunta\": \"...\", \"id_referencia\": \"{nombre}\"}}\n"
                    f"---"
                )
                f.write(prompt_final + "\n")

print("Archivo 'prompts.txt' generado correctamente.")