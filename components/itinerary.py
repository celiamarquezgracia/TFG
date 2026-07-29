"""
components/itinerary.py
========================
Renderizado del panel lateral del itinerario.
Solo se invoca cuando estado["itinerario_actual"]["dias"] no está vacío.
Incluye:
  - render_itinerary_panel(): muestra los días y actividades del plan.
  - build_export_text(): construye el texto Markdown para descargar.
"""
from __future__ import annotations
import streamlit as st
# Emojis de franja horaria para enriquecer la visualización
_SLOT_ICONS: dict[str, str] = {
    "mañana":   "🌅",
    "mediodia": "☀️",
    "mediodía": "☀️",
    "tarde":    "🌇",
    "noche":    "🌙",
}
def _icon_for_slot(slot: str) -> str:
    return _SLOT_ICONS.get(slot.lower(), "📌")
def _render_activity(act: dict | str) -> None:
    """Renderiza una actividad individual dentro de un día."""
    if isinstance(act, str):
        st.markdown(f"""
        <div class="activity-item">
            <div class="activity-name">📌 {act}</div>
        </div>
        """, unsafe_allow_html=True)
        return
    nombre   = act.get("nombre")   or act.get("lugar")      or act.get("name", "Actividad")
    horario  = act.get("horario")  or act.get("hora")        or act.get("time", "")
    duracion = act.get("duracion") or act.get("duration", "")
    tipo     = act.get("tipo")     or act.get("type", "")
    detalle  = " · ".join(filter(None, [horario, duracion, tipo]))
    detail_html = f'<div class="activity-detail">{detalle}</div>' if detalle else ""
    st.markdown(f"""
    <div class="activity-item">
        <div class="activity-name">📍 {nombre}</div>
        {detail_html}
    </div>
    """, unsafe_allow_html=True)
def render_itinerary_panel(itinerario: dict) -> None:
    """
    Renderiza el panel completo del itinerario.
    Parámetros
    ----------
    itinerario : dict
        Estado["itinerario_actual"] con estructura:
        {
          "destino": str,
          "dias": {
            "<nombre_dia>": [ {actividad}, ... ] | { "<franja>": [...] }
          }
        }
    """
    destino = itinerario.get("destino", "Jaén")
    dias    = itinerario.get("dias", {})
    st.markdown(f"""
    <div class="itinerary-panel">
        <h3>📋 Plan de viaje · {destino}</h3>
    </div>
    """, unsafe_allow_html=True)
    if not dias:
        st.markdown(
            '<p style="color:var(--cream-muted); font-size:0.85rem; padding:8px 0;">'
            'El itinerario aún está vacío.</p>',
            unsafe_allow_html=True
        )
        return
    for nombre_dia, contenido in dias.items():
        st.markdown(f"""
        <div class="itinerary-day">
            <div class="itinerary-day-title">📅 {nombre_dia}</div>
        </div>
        """, unsafe_allow_html=True)
        # Contenido puede ser lista de actividades o dict por franjas
        if isinstance(contenido, list):
            for act in contenido:
                _render_activity(act)
        elif isinstance(contenido, dict):
            for franja, actividades in contenido.items():
                icono = _icon_for_slot(franja)
                st.markdown(
                    f'<div style="font-size:0.78rem; color:var(--cream-muted); '
                    f'margin: 8px 0 4px; font-weight:600;">{icono} {franja.capitalize()}</div>',
                    unsafe_allow_html=True
                )
                if isinstance(actividades, list):
                    for act in actividades:
                        _render_activity(act)
                else:
                    _render_activity(actividades)
        st.markdown('<hr class="gold-divider">', unsafe_allow_html=True)
    # ── Botones de acción ─────────────────────────────────────────
    col_export, col_clear = st.columns(2)
    with col_export:
        md_text = build_export_text(itinerario)
        st.download_button(
            label="⬇️ Exportar",
            data=md_text.encode("utf-8"),
            file_name=f"itinerario_{destino.lower()}.md",
            mime="text/markdown",
            key="btn_export",
            use_container_width=True,
        )
    with col_clear:
        with st.container():
            st.markdown('<div class="btn-secondary">', unsafe_allow_html=True)
            if st.button("🗑️ Limpiar", key="btn_clear_itinerary", use_container_width=True):
                st.session_state.estado["itinerario_actual"] = {
                    "destino": "Jaén",
                    "dias": {}
                }
                st.rerun()
            st.markdown('</div>', unsafe_allow_html=True)
def build_export_text(itinerario: dict) -> str:
    """
    Construye el texto Markdown del itinerario para exportar.
    Parámetros
    ----------
    itinerario : dict
        El itinerario completo con destino y dias.
    Retorna
    -------
    str
        Texto Markdown listo para descargar.
    """
    destino = itinerario.get("destino", "Jaén")
    dias    = itinerario.get("dias", {})
    lines = [f"# 🏛️ Itinerario de viaje: {destino}\n"]
    for nombre_dia, contenido in dias.items():
        lines.append(f"\n## 📅 {nombre_dia}\n")
        if isinstance(contenido, list):
            for act in contenido:
                if isinstance(act, str):
                    lines.append(f"- 📍 {act}")
                else:
                    nombre  = act.get("nombre") or act.get("lugar") or act.get("name", "Actividad")
                    horario = act.get("horario") or act.get("hora") or ""
                    prefix  = f"**{horario}** — " if horario else ""
                    lines.append(f"- {prefix}📍 {nombre}")
        elif isinstance(contenido, dict):
            for franja, actividades in contenido.items():
                lines.append(f"\n### {franja.capitalize()}")
                actos = actividades if isinstance(actividades, list) else [actividades]
                for act in actos:
                    if isinstance(act, str):
                        lines.append(f"- 📍 {act}")
                    else:
                        nombre = act.get("nombre") or act.get("lugar") or act.get("name", "Actividad")
                        lines.append(f"- 📍 {nombre}")
    lines.append("\n\n---\n*Generado por el Asistente Turístico de Jaén · TFG*")
    return "\n".join(lines)