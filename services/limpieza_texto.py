"""
services/limpieza_texto.py
===========================
Conversión del texto crudo de un chunk en prosa presentable.

POR QUÉ EXISTE ESTE MÓDULO
--------------------------
Los chunks se indexaron con una forma pensada para el buscador, no para
leerse. Empiezan por una cabecera ("Restaurante: Grazie Mille."), encadenan
etiquetas de campo ("Puntuación:", "Características:") y guardan las listas
tal como las devolvió el scraper, con corchetes y comillas de Python:

    Características: ['Tipos de cocina', 'Italiana, Pizza, Mediterránea',
    'Tipos de comidas', 'Cenas', '€€ - €€€', 'VENTAJAS', 'A domicilio', …

Apertus-8B no reformula eso: lo copia. Por eso el agente geo dejó de pedirle
en el prompt que no lo hiciera —no funcionaba— y pasó a entregarle el texto ya
legible, de modo que copiarlo dejara de ser un problema.

La limpieza vivía dentro de 'geo_agent.py', así que el validador de
itinerarios no la tenía: rellenaba las descripciones de las paradas con el
texto crudo y la línea de tiempo mostraba al turista los corchetes y las
comillas literales. Vive aquí, y no en un agente, porque el problema es del
formato de los datos y lo sufre todo el que los enseñe.
"""

import re
import unicodedata

# ---------------------------------------------------------------------------
# Configuración
# ---------------------------------------------------------------------------

# Longitud por defecto del texto resultante. Sin tope, fichas como la del
# Parador encadenan más de treinta servicios.
MAX_CARACTERES_DEFECTO: int = 320

# Verbos y coletillas con que las fuentes scrapeadas envuelven el nombre real
# de una entidad ("Admirar la Basílica de San Ildefonso", "Pasear por la Plaza
# de Santa María"). Viven aquí, en el módulo de más abajo, y no en el motor de
# búsqueda: los necesitan tanto la clave canónica con la que se deduplica como
# el nombre que se le enseña al turista al citar las fuentes.
VERBOS_ENVOLTORIO: tuple[str, ...] = (
    "visitar", "admirar", "conocer", "pasear por", "pasear", "ver",
    "descubrir", "recorrer", "explorar", "disfrutar de",
    "almorzar en", "cenar en", "comer en", "alojarse en",
)

# Coletillas con las que las guías rematan el título de una ficha.
_COLETILLA_FINAL = r",\s*(?:y\s+)?un[oa]\s+de\s+l[oa]s\s+.*$"

# Palabras que no distinguen un sitio de otro al comparar dos nombres.
# "jaen" entra en la lista porque acompaña a media colección.
_PALABRAS_SIN_PESO: frozenset[str] = frozenset({
    "de", "del", "la", "el", "los", "las", "un", "una", "y", "en", "al", "a",
    "por", "tour", "visita", "guiada", "jaen",
})

# Etiquetas de campo con las que se indexaron los chunks, y la forma en prosa
# con la que se sustituyen. Prohibirlas en el prompt NO funciona: el modelo las
# copia igualmente (se probó, y seguía escribiendo "Puntuación: 3,0.
# Categoria: 3 estrellas."). Se eliminan del texto para que, aunque el modelo
# copie, lo que copie ya se lea como una frase.
_ETIQUETAS_A_PROSA: tuple[tuple[str, str], ...] = (
    (r"Puntuaci[oó]n\s*:\s*",             "valoración de "),
    (r"Categor[ií]a\s*:\s*",              "categoría de "),
    # "habitaciones con Habitaciones insonorizadas..." quedaba redundante,
    # porque los valores del campo ya empiezan por "Habitaciones".
    (r"Detalles de habitaci[oó]n\s*:\s*", "cuenta con "),
    (r"Tipos disponibles\s*:\s*",         "dispone de "),
    (r"Tipos de cocina\s*,?\s*",          "cocina "),
    (r"Tipos de comidas\s*,?\s*",         "sirve "),
    (r"Servicios\s*:\s*",                 "ofrece "),
    (r"Rango de precio\s*:\s*",           "precio "),
    # "Horario:" NO se elimina, a propósito. El scraper metió bajo ese campo
    # el texto de presentación de algunos monumentos, así que la etiqueta
    # aparece encabezando descripciones que no hablan de horarios. Se probó a
    # quitarla y se decidió dejarla: el campo indica de dónde sale el dato.
    (r"Caracter[ií]sticas\s*:\s*",        ""),
    (r"Descripci[oó]n\s*:\s*",            ""),
    (r"VENTAJAS\s*,?\s*",                 ""),
    (r"Idiomas\s*:\s*",                   "idiomas: "),
)


# ---------------------------------------------------------------------------
# Funciones públicas
# ---------------------------------------------------------------------------

def nombre_presentable(nombre: str) -> str:
    """
    Quita el verbo con que las guías envuelven el nombre de una entidad.

    Los nombres llegan de las fuentes scrapeadas tal como titulaban ellas, y
    varios empiezan por el verbo ("Visitar el Parque del Seminario", "Pasear
    por la Plaza de Santa María") o rematan con una coletilla ("Puerta del
    Ángel, uno de los lugares que ver"). Sirven para buscar, pero no para
    enseñárselos al turista.

    Parámetros
    ----------
    nombre : str  Nombre tal cual viene en los metadatos o en el chunk.

    Retorna
    -------
    str  Nombre limpio, apto para citar.
    """
    limpio = (nombre or "").strip()
    if not limpio:
        return ""

    sin_acentos = _sin_acentos(limpio)
    for verbo in VERBOS_ENVOLTORIO:
        if sin_acentos.startswith(verbo + " "):
            limpio = limpio[len(verbo) + 1:].strip()
            break

    limpio = re.sub(r"^(?:el|la|los|las)\s+", "", limpio, flags=re.I)
    limpio = re.sub(_COLETILLA_FINAL, "", limpio, flags=re.I)

    return limpio.strip() or nombre


def mismo_sitio(nombre_a: str, nombre_b: str) -> bool:
    """
    Indica si dos nombres se refieren con bastante seguridad al mismo sitio.

    Las fuentes scrapeadas titulan la misma entidad de varias formas, y al
    citar las fuentes de una respuesta salían las tres: "Baños Árabes",
    "Baños árabes y Palacio de Villardompardo" y "Tour por los Baños Árabes y
    el Palacio de Villardompardo". Se comparan los conjuntos de palabras, sin
    artículos ni gentilicio, y se consideran el mismo sitio cuando uno está
    contenido en el otro.

    Exige al menos DOS palabras con contenido en el nombre corto. Sin esa
    condición, "Museo de Jaén" —que se queda en {museo}— absorbería al "Museo
    Banco de España de Jaén", que es otro museo distinto.

    Parámetros
    ----------
    nombre_a, nombre_b : str  Nombres a comparar.

    Retorna
    -------
    bool  True si uno es una variante del otro.
    """
    def _claves(nombre: str) -> set[str]:
        palabras = re.findall(r"\w+", _sin_acentos(nombre))
        return {p for p in palabras if p not in _PALABRAS_SIN_PESO}

    claves_a, claves_b = _claves(nombre_a), _claves(nombre_b)
    if not claves_a or not claves_b:
        return False

    menor = claves_a if len(claves_a) <= len(claves_b) else claves_b
    mayor = claves_b if menor is claves_a else claves_a

    return len(menor) >= 2 and menor <= mayor


def extraer_nombre_entidad(texto: str) -> str:
    """
    Devuelve el nombre que encabeza un chunk, sin la etiqueta del tipo.

    Todos los chunks empiezan igual: "Lugar: <nombre>.", "Restaurante:
    <nombre>." u "Hotel: <nombre>.". Es la vía para citar las fuentes de una
    respuesta por su nombre sin arrastrar el texto entero.

    Parámetros
    ----------
    texto : str  Texto del chunk tal como está en ChromaDB.

    Retorna
    -------
    str  Nombre de la entidad listo para citar, o "" si no lleva cabecera.
    """
    coincidencia = re.match(
        r"\s*(?:Lugar|Restaurante|Hotel)\s*:\s*([^.]{1,80})\.",
        texto or "",
        flags=re.I,
    )
    if not coincidencia:
        return ""
    return nombre_presentable(coincidencia.group(1))


def limpiar_texto_chunk(
    texto: str,
    nombre: str = "",
    max_caracteres: int = MAX_CARACTERES_DEFECTO,
) -> str:
    """
    Convierte el texto crudo de un chunk en prosa presentable.

    Quita la cabecera del tipo, los campos vacíos, las listas de Python y las
    etiquetas de campo, y recorta el resultado por el final de una frase.

    Parámetros
    ----------
    texto          : str  Texto del chunk tal como está en ChromaDB.
    nombre         : str  Nombre de la entidad, que suele venir repetido al
                          principio. Solo se elimina si ENCABEZA el texto:
                          quitarlo en mitad de una frase dejaba oraciones
                          rotas ("Bienvenido a, una fantástica opción").
    max_caracteres : int  Longitud máxima del resultado.

    Retorna
    -------
    str  Texto en prosa, sin corchetes, comillas ni campos vacíos.
    """
    limpio = " ".join((texto or "").split())

    # Cabecera "Hotel: Hotel Xauen." — el nombre ya se indica aparte.
    limpio = re.sub(
        r"^(Lugar|Restaurante|Hotel)\s*:\s*[^.]{0,80}\.\s*", "", limpio, flags=re.I
    )
    limpio = re.sub(r"^Descripci[oó]n\s*:\s*", "", limpio, flags=re.I)

    # Campos sin contenido: "Tipos disponibles: []", "Servicios: No especificado".
    limpio = re.sub(r"[^.:]{1,40}:\s*\[\s*\]\s*\.?", "", limpio)
    limpio = re.sub(r"[^.:]{1,40}:\s*(N/A|No especificado)\s*\.?", "", limpio, flags=re.I)

    # Listas de Python -> enumeración normal.
    limpio = re.sub(r"\[([^\[\]]*)\]", _lista_a_prosa, limpio)

    # Etiquetas de campo -> prosa.
    for patron, sustituto in _ETIQUETAS_A_PROSA:
        limpio = re.sub(patron, sustituto, limpio)

    if nombre:
        limpio = re.sub(rf"^{re.escape(nombre)}\s*[.:,]?\s*", "", limpio)

    limpio = re.sub(r"\s+([.,;])", r"\1", limpio)
    limpio = re.sub(r"\.\s*\.", ".", limpio)
    limpio = " ".join(limpio.split()).strip(" .,;")

    limpio = _quitar_repeticiones(limpio)

    if not limpio:
        return "Sin detalles adicionales."

    if len(limpio) > max_caracteres:
        corte = limpio[:max_caracteres]
        ultimo_punto = corte.rfind(". ")
        limpio = (
            corte[:ultimo_punto + 1] if ultimo_punto > max_caracteres // 2
            else corte.rsplit(" ", 1)[0] + "…"
        )

    # Se enseña tal cual en la línea de tiempo del itinerario, así que al menos
    # que cada frase empiece en mayúscula y el texto cierre con punto.
    limpio = limpio[0].upper() + limpio[1:]
    limpio = re.sub(
        r"([.!?])\s+([a-záéíóúüñ])",
        lambda c: f"{c.group(1)} {c.group(2).upper()}",
        limpio,
    )
    if limpio[-1] not in ".…":
        limpio += "."

    return limpio


# ---------------------------------------------------------------------------
# Auxiliares
# ---------------------------------------------------------------------------

def _sin_acentos(texto: str) -> str:
    """Devuelve el texto en minúsculas y sin tildes ni diacríticos."""
    return "".join(
        c for c in unicodedata.normalize("NFD", texto.lower())
        if unicodedata.category(c) != "Mn"
    )


def _lista_a_prosa(coincidencia: re.Match) -> str:
    """Convierte una lista literal de Python en una enumeración corriente."""
    elementos = [e.strip(" '\"") for e in coincidencia.group(1).split("',")]
    return ", ".join(e for e in elementos if e)


def _quitar_repeticiones(texto: str) -> str:
    """
    Elimina los fragmentos que aparecen dos veces en el mismo texto.

    Las fichas del scraper repiten datos entre campos: el rango de precio sale
    en 'Rango de precio' y otra vez dentro de 'Características', así que la
    descripción acababa diciendo "precio €€ - €€€ … sirve Cenas, €€ - €€€".
    Se comparan los fragmentos separados por coma o punto, sin distinguir
    mayúsculas, y se conserva solo la primera aparición.

    Parámetros
    ----------
    texto : str  Texto ya convertido a prosa.

    Retorna
    -------
    str  El mismo texto sin fragmentos repetidos.
    """
    # El corte exige un espacio DETRÁS del signo. Sin esa condición, "4.3" se
    # partía en "4." y "3", y la valoración salía como "Valoración de 4. 3".
    piezas = re.split(r"(?<=[.,])\s+", texto)

    conservadas: list[str] = []

    for pieza in piezas:
        clave = pieza.strip(" .,;").lower()

        # Los fragmentos muy cortos ("y", "de") se dejan pasar: repetirlos es
        # normal en una frase y quitarlos la rompería.
        if len(clave) > 3:
            anterior = " ".join(conservadas).lower()
            # Se comprueba por contenido, no por igualdad: el rango de precio
            # aparece con etiqueta ("precio €€ - €€€") y suelto dentro de las
            # características, y así también se detecta el segundo.
            if clave in anterior:
                continue

        conservadas.append(pieza)

    unido = " ".join(p for p in conservadas if p)
    unido = re.sub(r"\s+([.,;])", r"\1", unido)
    return " ".join(unido.split()).strip(" .,;")
