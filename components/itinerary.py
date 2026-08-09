"""
components/itinerary.py
=======================
Panel lateral del plan de viaje.

El agente planificador devuelve para cada parada bastante más de lo que la
versión anterior mostraba: descripción, distancia real respecto a la parada
anterior y avisos de horario. Aquí se aprovecha todo eso y se presenta como
una línea de tiempo, con los tramos de desplazamiento intercalados entre
paradas.

Para exportar se reutiliza 'formatear_itinerario_a_markdown', el formateador
que ya existía en services/ y que hasta ahora solo usaba la versión de
terminal. Así el .md descargado y el itinerario impreso por consola salen
del mismo sitio y no se pueden desincronizar.
"""

from __future__ import annotations

import html

import streamlit as st

from services.exportador_pdf import itinerario_a_pdf
from services.formateador_itinerario import (
    formatear_itinerario_a_markdown,
    minutos_libres,
    texto_tiempo_libre,
)

# ---------------------------------------------------------------------------
# Configuración
# ---------------------------------------------------------------------------

# Etiqueta legible por tipo de parada
_TIPO_ETIQUETA: dict[str, str] = {
    "lugar":       "Visita",
    "restaurante": "Mesa",
    "hotel":       "Alojamiento",
}

# Velocidad media a pie para estimar los tramos (5 km/h)
_KM_POR_MINUTO_A_PIE: float = 5.0 / 60.0

# A partir de esta distancia se sugiere ir en coche en lugar de andando
_UMBRAL_COCHE_KM: float = 1.0

# Iconos de tramo dibujados en línea: evitan depender de una librería externa
_ICONO_PIE = (
    '<svg width="11" height="11" viewBox="0 0 24 24" fill="none" '
    'stroke="currentColor" stroke-width="2" stroke-linecap="round" '
    'stroke-linejoin="round"><path d="M4 20h16"/><path d="M9 20V9l4-5 3 6 3 2"/></svg>'
)
_ICONO_COCHE = (
    '<svg width="11" height="11" viewBox="0 0 24 24" fill="none" '
    'stroke="currentColor" stroke-width="2" stroke-linecap="round" '
    'stroke-linejoin="round"><path d="M5 17h14M4 17V11l2-5h12l2 5v6"/>'
    '<circle cx="7.5" cy="17.5" r="1.5"/><circle cx="16.5" cy="17.5" r="1.5"/></svg>'
)


# ---------------------------------------------------------------------------
# Utilidades
# ---------------------------------------------------------------------------

def _esc(texto) -> str:
    """Escapa el texto antes de insertarlo en el HTML del panel."""
    return html.escape(str(texto), quote=False)


def _normalizar_actividades(contenido) -> list[dict]:
    """
    Devuelve siempre una lista plana de actividades.

    Tolera las dos formas que ha tenido el itinerario a lo largo del proyecto:
    una lista de actividades, o un diccionario agrupado por franjas horarias.
    """
    if isinstance(contenido, list):
        actividades = contenido
    elif isinstance(contenido, dict):
        actividades = []
        for valor in contenido.values():
            actividades.extend(valor if isinstance(valor, list) else [valor])
    else:
        actividades = [contenido]

    return [
        act if isinstance(act, dict) else {"nombre": str(act)}
        for act in actividades
    ]


def _texto_tramo(distancia_km: float, con_cuesta: bool = False) -> str:
    """
    Describe el desplazamiento entre dos paradas consecutivas.

    La distancia es geodésica: la línea recta entre las dos coordenadas, sin
    calles ni pendientes. Por eso el texto dice "en línea recta" y no promete
    un trayecto que el sistema no ha calculado.

    Cuando el tramo sube o baja del cerro de Santa Catalina, el tiempo a pie
    deja de tener sentido —entre la Catedral y el Castillo hay 876 metros en
    recta y unos 200 de desnivel— y se recomienda el coche sea cual sea la
    distancia.
    """
    if con_cuesta:
        return (
            f'<div class="jn-leg">{_ICONO_COCHE}'
            f"{round(distancia_km, 1)} km en línea recta · cuesta del cerro, "
            "mejor en coche</div>"
        )

    if distancia_km < _UMBRAL_COCHE_KM:
        minutos = max(1, round(distancia_km / _KM_POR_MINUTO_A_PIE))
        metros = int(round(distancia_km * 1000))
        return (
            f'<div class="jn-leg">{_ICONO_PIE}'
            f"{metros} m en línea recta · unos {minutos} min a pie</div>"
        )

    return (
        f'<div class="jn-leg">{_ICONO_COCHE}'
        f"{round(distancia_km, 1)} km en línea recta · mejor en coche</div>"
    )


def _html_parada(actividad: dict, es_ultima: bool) -> str:
    """Construye el bloque HTML de una parada de la línea de tiempo."""
    tipo = str(actividad.get("tipo", "lugar")).lower()
    etiqueta = _TIPO_ETIQUETA.get(tipo, "Parada")

    nombre = (
        actividad.get("nombre")
        or actividad.get("lugar")
        or actividad.get("name")
        or "Actividad"
    )
    hora = actividad.get("hora") or actividad.get("horario") or ""
    descripcion = actividad.get("descripcion") or ""

    partes: list[str] = [
        f'<div class="jn-stop tipo-{_esc(tipo)}{" ultima" if es_ultima else ""}">',
        f'<div class="jn-stop-time">{_esc(hora)}</div>',
        '<div class="jn-stop-body">',
        f'<div class="jn-stop-kind">{_esc(etiqueta)}</div>',
        f'<div class="jn-stop-name">{_esc(nombre)}</div>',
    ]

    if descripcion:
        partes.append(f'<p class="jn-stop-desc">{_esc(descripcion)}</p>')

    # Aviso de horario: lo marca el agente cuando el dato no es fiable.
    if actividad.get("advertencia"):
        aviso = actividad.get("mensaje_horario") or (
            "El horario de este sitio no consta con claridad en la base de "
            "datos. Conviene confirmarlo antes de ir."
        )
        partes.append(
            f'<div class="jn-stop-warn"><b>Comprueba el horario.</b> {_esc(aviso)}</div>'
        )

    partes.append("</div></div>")
    return "".join(partes)


# ---------------------------------------------------------------------------
# Panel
# ---------------------------------------------------------------------------

def render_panel_itinerario(itinerario: dict) -> None:
    """
    Dibuja el plan de viaje completo como línea de tiempo.

    Parámetros
    ----------
    itinerario : dict
        Estructura 'state["itinerario_actual"]':
        {"destino": str, "dias": {"<día>": [actividad, ...]}}
    """
    destino = itinerario.get("destino", "Jaén")
    dias = itinerario.get("dias", {}) or {}

    with st.container(key="jn-plan"):
        total_paradas = sum(
            len(_normalizar_actividades(contenido)) for contenido in dias.values()
        )
        n_dias = len(dias)
        resumen = (
            f"{n_dias} día{'s' if n_dias != 1 else ''} · "
            f"{total_paradas} parada{'s' if total_paradas != 1 else ''}"
        )

        st.markdown(
            f"""
            <div class="jn-plan-head">
              <span class="jn-plan-title">Tu plan por {_esc(destino)}</span>
              <span class="jn-plan-count">{_esc(resumen)}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if not dias:
            st.markdown(
                '<p class="jn-plan-empty">Todavía no hay nada planificado. '
                "Pídeme un itinerario y lo verás aparecer aquí.</p>",
                unsafe_allow_html=True,
            )
            return

        # -- Línea de tiempo por días ---------------------------------------
        for nombre_dia, contenido in dias.items():
            actividades = _normalizar_actividades(contenido)

            bloques: list[str] = [f'<div class="jn-day">{_esc(nombre_dia)}</div>']

            for i, actividad in enumerate(actividades):
                # El tramo se dibuja ANTES de la parada a la que conduce.
                distancia = actividad.get("distancia_desde_anterior_km", 0.0) or 0.0
                if i > 0 and distancia > 0:
                    bloques.append(_texto_tramo(
                        float(distancia),
                        bool(actividad.get("tramo_con_cuesta")),
                    ))

                # Los ratos sin nada programado se nombran en lugar de dejar un
                # salto de horas sin explicación. No son paradas del plan: se
                # calculan al pintar y no tocan el itinerario.
                if i > 0:
                    libres = minutos_libres(actividades[i - 1], actividad, distancia)
                    if libres:
                        bloques.append(
                            f'<div class="jn-libre">{_esc(texto_tiempo_libre(libres))}'
                            "</div>"
                        )

                bloques.append(
                    _html_parada(actividad, es_ultima=(i == len(actividades) - 1))
                )

            st.markdown("".join(bloques), unsafe_allow_html=True)

        # -- Acciones --------------------------------------------------------
        col_pdf, col_md, col_limpiar = st.columns([3, 3, 2], gap="small")
        nombre_base = f"itinerario-{str(destino).lower().replace(' ', '-')}"

        with col_pdf:
            # El PDF es el formato con el que el turista se lleva el plan
            # encima, así que va primero. Se genera al vuelo desde la misma
            # estructura de datos que pinta el panel.
            st.download_button(
                label="Descargar PDF",
                data=itinerario_a_pdf(itinerario),
                file_name=f"{nombre_base}.pdf",
                mime="application/pdf",
                key="jn-export-pdf",
                use_container_width=True,
                type="primary",
            )

        with col_md:
            st.download_button(
                label="Markdown",
                data=formatear_itinerario_a_markdown(itinerario).encode("utf-8"),
                file_name=f"{nombre_base}.md",
                mime="text/markdown",
                key="jn-export",
                use_container_width=True,
            )

        with col_limpiar:
            if st.button("Vaciar", key="jn-clear", use_container_width=True):
                st.session_state.estado["itinerario_actual"] = {
                    "destino": destino,
                    "dias": {},
                }
                st.rerun()
