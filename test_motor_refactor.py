"""test_motor_refactor.py - Verifica la refactorizacion del motor"""
import sys
sys.stdout.reconfigure(encoding="utf-8")

from services.motor_busqueda_geo import _construir_where, buscar_por_cercania

# 1. Test _construir_where
assert _construir_where(None) is None,          "ERROR: None sin filtros -> None"
assert _construir_where(None, None) is None,    "ERROR: None, None -> None"
assert _construir_where("") is None,            "ERROR: cadena vacia -> None"
assert _construir_where("restaurante") == {"tipo": "restaurante"}, "ERROR: tipo simple"
print("[OK] _construir_where OK")

# 2. Busqueda sin filtro de tipo (knowledge_agent: tipo_entidad=None)
print("\nBusqueda sin tipo (knowledge_agent)...")
res = buscar_por_cercania(
    query_texto  = "catedral de jaen historia",
    lat_origen   = 37.765,
    lon_origen   = -3.790,
    tipo_entidad = None,
    top_n        = 3,
    modo         = "semantico",
)
print(f"Resultados sin filtro de tipo: {len(res)}")
for r in res:
    print(f"  - {r['nombre']} | sim={r['similitud']}")

# 3. Busqueda de restaurantes (geo_agent: umbral=0.0)
print("\nBusqueda restaurantes (geo_agent)...")
res2 = buscar_por_cercania(
    query_texto      = "restaurante barato",
    lat_origen       = 37.765,
    lon_origen       = -3.790,
    tipo_entidad     = "restaurante",
    top_n            = 3,
    modo             = "geografico",
    umbral_similitud = 0.0,
)
print(f"Restaurantes encontrados: {len(res2)}")
for r in res2:
    print(f"  - {r['nombre']} | dist={r['distancia_km']}km")

print("\n[OK] Todos los tests pasaron")
