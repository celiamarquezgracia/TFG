"""
services/exportador_pdf.py
===========================
Exportación del itinerario a PDF, para que el turista se lo lleve impreso.

POR QUÉ NO SE CONVIERTE EL MARKDOWN
------------------------------------
Existía ya 'formatear_itinerario_a_markdown', y lo evidente sería pasar su
salida por un conversor. No se hace, por dos motivos:

  1. Ese Markdown usa emojis (🗺️, 🏛️, 🍴, 🚶, ⚠️) como iconos de sección. Las
     fuentes estándar de PDF no los tienen, así que saldrían como cuadros
     vacíos o romperían la codificación.
  2. El PDF no es el mismo documento. En pantalla la línea de tiempo se apoya
     en colores y en el panel lateral; sobre papel hace falta jerarquía
     tipográfica y que cada día empiece donde se le espera.

Así que el PDF se compone desde la MISMA estructura de datos que la pantalla
—'itinerario_actual'— y no desde un texto ya maquetado para otro medio. El
tiempo libre y las distancias se calculan con las funciones del formateador,
de modo que los tres soportes (panel, .md y .pdf) no puedan decir cosas
distintas.

DEPENDENCIA
-----------
Se usa 'reportlab'. Es la única biblioteca de PDF que se ha añadido al
proyecto, no necesita binarios externos —a diferencia de weasyprint o
wkhtmltopdf, que exigen GTK o un ejecutable aparte— y sus fuentes estándar
cubren el euro, que aparece en el rango de precio de los restaurantes. Con
'fpdf2' y su codificación latin-1 ese símbolo se pierde.
"""

from io import BytesIO
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from services.formateador_itinerario import minutos_libres, texto_tiempo_libre

# ---------------------------------------------------------------------------
# Configuración
# ---------------------------------------------------------------------------

# Paleta del sistema visual "Piedra y Olivar", la misma de la interfaz.
_OLIVAR = colors.HexColor("#4c5d33")
_TINTA  = colors.HexColor("#221f1a")
_SUAVE  = colors.HexColor("#8c8478")
_LINEA  = colors.HexColor("#d4c9b4")
_TEJA   = colors.HexColor("#a8492a")

_ETIQUETA_TIPO: dict[str, str] = {
    "lugar":       "VISITA",
    "restaurante": "MESA",
    "hotel":       "ALOJAMIENTO",
}

# Ancho de la columna de la hora. El resto se lo queda el cuerpo.
_ANCHO_HORA = 30 * mm

# Velocidad a pie, la misma que usan el panel y el Markdown.
_KM_POR_MINUTO = 5.0 / 60.0

# Nota al pie. Las distancias son geodésicas y el turista tiene que saberlo:
# es el documento que se lleva encima, no puede prometer un trayecto que el
# sistema no ha calculado.
_PIE = (
    "Las distancias son en línea recta entre coordenadas; no siguen el "
    "callejero. Los horarios de apertura conviene confirmarlos antes de ir."
)


def _limpiar(texto) -> str:
    """
    Deja el texto en caracteres que las fuentes estándar saben pintar.

    Los nombres y descripciones vienen del scraping y pueden traer emojis o
    símbolos raros. Las fuentes base del PDF trabajan sobre cp1252, así que lo
    que no entre ahí se descarta en lugar de reventar la generación entera.

    Parámetros
    ----------
    texto : str  Texto de origen.

    Retorna
    -------
    str  Texto seguro y ya escapado para el marcado de reportlab.
    """
    limpio = str(texto or "")
    limpio = limpio.encode("cp1252", errors="ignore").decode("cp1252")
    return escape(" ".join(limpio.split()))


def _estilos() -> dict:
    """Construye los estilos de párrafo del documento."""
    base = getSampleStyleSheet()["Normal"]

    def estilo(nombre, **opciones):
        return ParagraphStyle(nombre, parent=base, **opciones)

    return {
        "titulo": estilo(
            "jn_titulo", fontName="Helvetica-Bold", fontSize=20, leading=24,
            textColor=_TINTA, spaceAfter=2,
        ),
        "subtitulo": estilo(
            "jn_subtitulo", fontName="Helvetica", fontSize=10, leading=13,
            textColor=_SUAVE, spaceAfter=14,
        ),
        "dia": estilo(
            "jn_dia", fontName="Helvetica-Bold", fontSize=12, leading=15,
            textColor=_OLIVAR, spaceBefore=10, spaceAfter=6,
        ),
        "hora": estilo(
            "jn_hora", fontName="Helvetica-Bold", fontSize=9, leading=12,
            textColor=_TINTA, alignment=TA_RIGHT,
        ),
        "tipo": estilo(
            "jn_tipo", fontName="Helvetica", fontSize=7, leading=9,
            textColor=_SUAVE, spaceAfter=1,
        ),
        "nombre": estilo(
            "jn_nombre", fontName="Helvetica-Bold", fontSize=10.5, leading=13,
            textColor=_TINTA, spaceAfter=2,
        ),
        "descripcion": estilo(
            "jn_desc", fontName="Helvetica", fontSize=8.5, leading=11.5,
            textColor=_TINTA, spaceAfter=2,
        ),
        "aviso": estilo(
            "jn_aviso", fontName="Helvetica-Oblique", fontSize=8, leading=10.5,
            textColor=_TEJA, spaceAfter=2,
        ),
        "tramo": estilo(
            "jn_tramo", fontName="Helvetica", fontSize=7.5, leading=10,
            textColor=_SUAVE, leftIndent=_ANCHO_HORA + 6, spaceAfter=3,
        ),
        "libre": estilo(
            "jn_libre", fontName="Helvetica-Oblique", fontSize=7.5, leading=10,
            textColor=_SUAVE, leftIndent=_ANCHO_HORA + 6, spaceAfter=3,
        ),
    }


def _texto_tramo(actividad: dict) -> str:
    """Describe el desplazamiento hasta una parada, o "" si no procede."""
    km = actividad.get("distancia_desde_anterior_km", 0.0) or 0.0
    if km <= 0:
        return ""

    if actividad.get("tramo_con_cuesta"):
        return (
            f"{round(km, 1)} km en línea recta &#183; se salva el desnivel del "
            "cerro de Santa Catalina: mejor en coche"
        )

    if km < 1.0:
        minutos = max(1, round(km / _KM_POR_MINUTO))
        return f"{int(round(km * 1000))} m en línea recta &#183; unos {minutos} min a pie"

    return f"{round(km, 1)} km en línea recta &#183; mejor en coche"


def _bloque_parada(actividad: dict, estilos: dict) -> Table:
    """Monta la fila de una parada: la hora a la izquierda y el resto a la derecha."""
    cuerpo = [
        Paragraph(_ETIQUETA_TIPO.get(actividad.get("tipo", ""), "PARADA"), estilos["tipo"]),
        Paragraph(_limpiar(actividad.get("nombre", "Actividad")), estilos["nombre"]),
    ]

    descripcion = _limpiar(actividad.get("descripcion", ""))
    if descripcion:
        cuerpo.append(Paragraph(descripcion, estilos["descripcion"]))

    if actividad.get("advertencia"):
        aviso = _limpiar(actividad.get("mensaje_horario", "")) or (
            "El horario de este sitio no consta con claridad. Conviene "
            "confirmarlo antes de ir."
        )
        cuerpo.append(Paragraph("Comprueba el horario. " + aviso, estilos["aviso"]))

    tabla = Table(
        [[Paragraph(_limpiar(actividad.get("hora", "")), estilos["hora"]), cuerpo]],
        colWidths=[_ANCHO_HORA, None],
    )
    tabla.setStyle(TableStyle([
        ("VALIGN",        (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING",   (0, 0), (0, 0), 0),
        ("RIGHTPADDING",  (0, 0), (0, 0), 8),
        ("LEFTPADDING",   (1, 0), (1, 0), 8),
        ("TOPPADDING",    (0, 0), (-1, -1), 2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        # Filete vertical que hace de línea de tiempo.
        ("LINEBEFORE",    (1, 0), (1, 0), 0.7, _LINEA),
    ]))
    return tabla


def _pie_de_pagina(lienzo, documento) -> None:
    """Dibuja la nota y el número de página en cada hoja."""
    lienzo.saveState()
    lienzo.setFont("Helvetica", 6.5)
    lienzo.setFillColor(_SUAVE)
    lienzo.drawString(20 * mm, 12 * mm, _PIE)
    lienzo.drawRightString(A4[0] - 20 * mm, 12 * mm, str(documento.page))
    lienzo.restoreState()


def itinerario_a_pdf(itinerario: dict) -> bytes:
    """
    Compone el itinerario como documento PDF.

    Parámetros
    ----------
    itinerario : dict
        Estructura 'state["itinerario_actual"]':
        {"destino": str, "dias": {"<día>": [actividad, ...]}}

    Retorna
    -------
    bytes  Contenido del PDF, listo para 'st.download_button'.
    """
    destino = itinerario.get("destino", "Jaén")
    dias    = itinerario.get("dias", {}) or {}
    estilos = _estilos()

    memoria = BytesIO()
    documento = SimpleDocTemplate(
        memoria, pagesize=A4,
        leftMargin=20 * mm, rightMargin=20 * mm,
        topMargin=18 * mm, bottomMargin=20 * mm,
        title=f"Itinerario por {destino}",
        author="Guía de Jaén",
    )

    paradas = sum(len(a) for a in dias.values())
    elementos = [
        Paragraph(_limpiar(f"Itinerario por {destino}"), estilos["titulo"]),
        Paragraph(
            "%d día%s &#183; %d parada%s"
            % (len(dias), "s" if len(dias) != 1 else "",
               paradas, "s" if paradas != 1 else ""),
            estilos["subtitulo"],
        ),
    ]

    for indice, (nombre_dia, actividades) in enumerate(dias.items()):
        # Cada día empieza en su propia hoja salvo el primero: sobre papel se
        # consulta un día cada vez.
        if indice:
            elementos.append(PageBreak())
        elementos.append(Paragraph(_limpiar(nombre_dia).upper(), estilos["dia"]))

        for i, actividad in enumerate(actividades):
            if i:
                tramo = _texto_tramo(actividad)
                if tramo:
                    elementos.append(Paragraph(tramo, estilos["tramo"]))

                libres = minutos_libres(
                    actividades[i - 1], actividad,
                    actividad.get("distancia_desde_anterior_km", 0.0) or 0.0,
                )
                if libres:
                    elementos.append(
                        Paragraph(texto_tiempo_libre(libres), estilos["libre"])
                    )

            # La parada no se parte entre dos hojas.
            elementos.append(KeepTogether(_bloque_parada(actividad, estilos)))

    if not dias:
        elementos.append(
            Paragraph("Todavía no hay nada planificado.", estilos["descripcion"])
        )

    elementos.append(Spacer(1, 6 * mm))

    documento.build(elementos, onFirstPage=_pie_de_pagina, onLaterPages=_pie_de_pagina)
    return memoria.getvalue()
