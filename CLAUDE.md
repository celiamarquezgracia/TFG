# CLAUDE.md — Contexto del proyecto TFG (Asistente Turístico de Jaén)

> Este archivo existe en **dos sitios, y deben mantenerse idénticos**:
>
> - `/home/mmg/TFG_Celia/CLAUDE.md` — raíz de trabajo. Es el que Claude Code carga al abrir la
>   sesión desde ahí, que es lo habitual.
> - `TFG/CLAUDE.md` — dentro del repositorio, **versionado a propósito** desde el 2026-08-03, para
>   que la documentación viaje con el código y quede constancia en el historial.
>
> Al editarlo hay que **copiarlo al otro sitio y commitear la copia del repo**; si no, se
> desincronizan y Claude parte de información obsoleta. (Este fichero decía antes lo contrario:
> que no debía commitearse. Esa indicación ya no aplica.)

---

## 1. Qué es este proyecto

TFG de **Celia Márquez** (Universidad de Jaén). Es un **asistente turístico conversacional para la
ciudad de Jaén** construido como un **sistema multi-agente con LangGraph** sobre un **RAG
geo-semántico** (ChromaDB) y una **interfaz Streamlit**.

Todo el código, comentarios, prompts y documentación están **en español**. Mantén ese idioma.

- Repositorio: `TFG/` → `https://github.com/celiamarquezUJA/TFG.git` (rama `main`).
- La raíz `/home/mmg/TFG_Celia/` NO es un repo git; solo contiene `TFG/` y este archivo.
- **Todos los comandos se ejecutan desde `TFG/`**: muchos scripts usan rutas relativas
  (`JSON/...`, `./chroma_db2`) y fallan si se lanzan desde otro directorio.

### Preferencias de trabajo (recordatorio)
- Antes de tocar código, **preguntar siempre** si se crea rama nueva o se usa una existente.
- **Nunca** añadir `Co-Authored-By: Claude` ni atribución de Anthropic en commits o PRs.

---

## 2. Arquitectura

### 2.1 Grafo de agentes (`agents/graph.py`)

```
[START] → router (agente_conversacional)
             │
   ┌─────────┼────────────┬──────────────────┐
   ▼         ▼            ▼                  ▼
 [END]  knowledge        geo            itinerary → validator → [END]
        (RAG cultural) (cercanía)     (planificador)
```

El router clasifica la intención con `with_structured_output(ClasificacionIntencion)` y enruta:

| Intención               | Nodo destino | Qué hace |
|-------------------------|--------------|----------|
| `conversacion`          | END (responde el propio router) | Saludos, cortesía. Tiene prohibido recomendar sitios. |
| `pregunta_libre`        | `knowledge`  | RAG cultural/histórico, modo **semántico** (ignora distancia), umbral 0.35. |
| `recomendacion_geo`     | `geo`        | Recomendaciones por proximidad, modo **geográfico**, umbral 0.0. |
| `planificar_itinerario` | `itinerary`  | Genera/edita itinerario estructurado (Pydantic) + distancias Haversine. |

### 2.2 Estado compartido (`agents/state.py`)

`AgentState` (TypedDict) es la pizarra del grafo:
`messages` (con reducer `add_messages`), `intencion_detectada`, `destino`, `ubicacion_actual`
(por defecto **lat 37.765 / lon -3.790**, Plaza de Santa María; las claves son `lat` y `lon`),
`itinerario_actual` (`{destino, dias:{}}`), `contexto_recuperado` y `candidatos_itinerario`.
Cada nodo devuelve **solo** los campos que modifica.

`candidatos_itinerario` guarda las entidades recuperadas por el planificador en forma estructurada
(`{nombre, tipo, texto}`). El validador las necesita para completar los días que el LLM deja a
medias, corregir tipos mal etiquetados y rellenar descripciones desde el texto original.

### 2.3 Capa de servicios (`services/`)

- `motor_busqueda_geo.py` — **núcleo del RAG**. Cliente ChromaDB **singleton** creado al importar
  el módulo (crítico: el índice HNSW de Chroma 0.4.x vive en RAM). `buscar_por_cercania()` pide
  candidatos, deduplica por `nombre_entidad` normalizado, filtra por umbral de similitud
  (`similitud = max(0, 1 - distancia_coseno)`) y ordena por distancia física o relevancia según
  `modo`.
  **Ojo con el tamaño del pool**: `top_k_candidatos` (por defecto `TOP_K_SEMANTICO=15`) recorta
  ANTES de deduplicar, y como hay varios chunks por entidad, un pool pequeño colapsa a muy pocas
  entidades únicas. Medido sobre `tipo='lugar'`: pool 15 → 12 entidades y solo **2 con
  coordenadas**; pool 150 → ~66 entidades y ~40 con coordenadas. Las que no tienen coordenadas
  reciben 999 km y el orden geográfico las hunde. El planificador pide 150 por eso.
  También expone `normalizar_nombre_entidad()`, `construir_mapa_coordenadas()` y
  `buscar_coordenadas()`, que usan tanto el planificador como el validador.
- `geo_utils.py` — Haversine.
- `formateador_itinerario.py` — itinerario → Markdown con emojis, tiempos de desplazamiento a pie
  (5 km/h) y bloques de advertencia.
- `restricciones_tiempo.py` — validación de horarios de apertura y duración de actividades.
  Lo usa el validador para rellenar `advertencia` / `mensaje_horario`.

### 2.4 Interfaz (`app.py` + `components/`)

Rediseñada en la rama `rediseno-interfaz` (sistema visual **"Piedra y Olivar"**: fondo caliza,
acento olivar `#4c5d33`, apoyo teja; Source Serif 4 + Inter). `.streamlit/config.toml` y
`styles/main.css` comparten paleta y deben tocarse a la vez.

Claves de la implementación:
- **El texto del asistente se pinta con `st.markdown(contenido)` sin `unsafe_allow_html`.** Antes
  se incrustaba en un `<div>` propio y el Markdown del LLM salía literal (con los asteriscos a la
  vista); además ahora el contenido del modelo no puede inyectar HTML.
- El "envoltorio" visual de cada mensaje se ancla con `st.container(key=...)` → clase
  `.st-key-<key>`, más estable que las clases internas de Streamlit.
- **Indicador de progreso por nodo**: `app.py` recorre el grafo con
  `grafo.stream(estado, stream_mode=["updates", "values"])`; `updates` da el nodo que termina y
  `values` el estado completo (se toma el último). Con la intención que devuelve el router se
  anticipa el nodo siguiente, así el indicador cuenta lo que está pasando y no lo que ya pasó.
  Hay repliegue a `grafo.invoke()` si el streaming falla.
- Cada respuesta lleva pie de metadatos (ruta del grafo, nº de fragmentos, latencia) y un
  desplegable con **los fragmentos recuperados**: es la prueba visible de que responde con el RAG.
- No hay pantalla de bienvenida con botón "Comenzar": el propio estado vacío hace de portada y las
  sugerencias arrancan la conversación.
- Estado de sesión: `estado`, `mensajes`, `pendiente`, `ultima_latencia`. El turno va en dos fases
  (guardar en `pendiente` + `rerun`, luego procesar) para que la pregunta aparezca al instante.
- El panel de itinerario es una línea de tiempo con descripciones, avisos de horario y tramos de
  desplazamiento; exporta reutilizando `formatear_itinerario_a_markdown` de `services/`.

`chat_loop.py` es el equivalente por terminal (útil para depurar sin Streamlit).

---

## 3. Datos y pipeline de conocimiento

```
scrappers/*.py  →  JSON/{lugares,restaurantes_jaen,hoteles_jaen}.json
      │              (95 lugares, 66 restaurantes, 19 hoteles)
      ▼
conjuntoValidacion/prompts.py  →  prompts.txt  (1,9 MB, chunking + 4 roles por chunk)
      ├─► conjuntoValidacion/guardar_chunks.py → JSON/base_conocimiento_chunks.json (647 chunks)
      └─► conjuntoValidacion/conjunto.py (Ollama qwen2.5:7b local)
                → JSON/conjunto_evaluacion_final.json (2.664 pares pregunta↔chunk, "golden dataset")
      ▼
embeddings/embeddings.py  →  chroma_db2/  (colección "jaen_conocimiento")
```

**Fuentes scrapeadas**: TripAdvisor (restaurantes y hoteles, con Selenium/undetected-chromedriver),
Civitatis, GetYourGuide, guias-viajar, conociendoespana, viajeroscallejeros, losviajesdedomi,
mochileandoporelmundo, elmesondespeñaperros, andalucia.org. Geocodificación con Nominatim (geopy).

**Estado real de ChromaDB** (verificado ejecutando `diagnostico_chroma.py`):
- 550 documentos, embeddings de **4096 dimensiones**, espacio `cosine`.
- Metadatos: `tipo` (**lugar 305 / restaurante 192 / hotel 53**), `nombre_entidad`,
  `latitud`/`longitud` (**89 documentos sin coordenadas**, casi todos chunks de descripción
  troceada de lugares), `chunk_id`.
- `embeddings.py` **descarta** los chunks que son solo coordenadas (97 de 647) y las inyecta como
  metadatos del resto → 550 indexados.
- ⚠️ Solo **486 de los 550** documentos indexados coinciden con el `base_conocimiento_chunks.json`
  actual: **la BD está ligeramente desincronizada** con el JSON. Si se toca el JSON, hay que
  reindexar (`python embeddings/embeddings.py`, borra y recrea la colección).
- `chroma_db2/b4d17566-.../` es un índice HNSW **huérfano** de una colección anterior; el segmento
  vectorial activo es `ff6781d4-...`. No borrar sin comprobar antes.

---

## 4. Modelos e infraestructura

Todo va contra endpoints OpenAI-compatible externos. Variables en `TFG/.env`:

| Variable | Uso |
|----------|-----|
| `URL_ALEMANIA` + `TOKEN` | Servidor alemán: LLM de chat y embeddings |
| `URL_UJA` + `TOKEN_UJA`  | Servidor de la UJA: reranker Qwen3 y juez Gemma |

- **LLM principal**: `"15 - Apertus-8B-Instruct-2509 - A new swiss model from September 2025"`
  (el nombre largo **es** el id del modelo). Está hardcodeado como `_MODEL_CHAT` en 4 archivos:
  `conversational_agent.py`, `knowledge_agent.py`, `geo_agent.py`, `itinerary_agent.py`.
- **Embeddings**: `alias-qwen3-8b-embeddings` (4096 dims).
- **Reranker** (solo en evaluación): `Qwen3-Reranker-0.6B` vía endpoint `/score` de la UJA.
- Temperaturas: router 0 · conversación 0.7 · knowledge/geo 0.2 · itinerario 0.1.

### ⚠️ Límite de `max_tokens` (medido, no suponer)

El despliegue **rechaza la petición de entrada** cuando `max_tokens` es demasiado alto: devuelve un
error del servidor **en 0,1-0,3 s** que el proxy disfraza de `502 Proxy Error - Error reading from
remote server`. Despista mucho, porque parece una caída de infraestructura y no lo es. Medido con el
prompt del planificador (~8.600 caracteres):

| `max_tokens` | peticiones correctas |
|--------------|----------------------|
| 6000 | 0/3 |
| 4000 | 1/3 |
| 2500 | **3/3** |
| 1500 | **3/3** |

`itinerary_agent.py` usa 2500, y un itinerario real ocupa entre 690 y 1.500 tokens de salida. **Si
hace falta más longitud, hay que generar por partes en varias llamadas, no subir este número.** El
cliente va además con `max_retries=0`: con los reintentos internos activos se multiplicaban con los
propios (3 × 3 = 9 peticiones) y un turno fallido llegó a durar 435 s.

El endpoint tiene también un **limitador de ráfagas** (`429 Too Many Requests`): al lanzar pruebas
en serie conviene espaciarlas unos segundos o los fallos se confunden con bugs del código.

---

## 5. Entorno de ejecución

### Entorno ya creado y verificado: `TFG/.venv310`

Entorno conda **Python 3.10** creado por prefijo dentro del repo (`.venv310` ya está en
`.gitignore`, así que no se sube). **Usarlo siempre**; el `python3` del sistema es 3.13 y ahí
`chromadb==0.4.14` no se puede instalar.

```bash
conda activate /home/mmg/TFG_Celia/TFG/.venv310
```

O sin activar, desde `TFG/`: `./.venv310/bin/python <script>` · `./.venv310/bin/streamlit run app.py`

Versiones instaladas y comprobadas: chromadb **0.4.14**, chroma-hnswlib 0.7.3, numpy 2.2.6,
langgraph 1.2.10, langchain-core 1.5.2, langchain-openai 1.4.1, openai 2.50.0, streamlit 1.60.0,
ragas 0.4.3, pandas 2.3.3, geopy, openpyxl, beautifulsoup4, lxml. `pip check` limpio.

**No instalados a propósito**: `selenium` y `undetected-chromedriver` (solo los usan los scrapers de
TripAdvisor, que ya se ejecutaron; necesitan un Chrome real). Instalarlos solo si hay que re-scrapear.

Verificado que funciona (julio 2026): el índice HNSW responde con filtro `where` pese a numpy 2.x,
el servidor de embeddings devuelve vectores de 4096 dims, y un `app.invoke()` completo
(router → geo → LLM) tarda ~11 s. `test_time_validator.py` y `test_itinerary_formatter.py` pasan.

### Notas y precauciones

1. **`.env`** existe en `TFG/` con las 4 variables (`TOKEN`, `TOKEN_UJA`, `URL_ALEMANIA`,
   `URL_UJA`). Está en `.gitignore`: **nunca commitearlo ni volcar su contenido en un chat o log**.
   `URL_ALEMANIA` apunta al Blablador de Jülich y `URL_UJA` a `ada01.ujaen.es` (esta última solo
   accesible desde la red de la UJA o por VPN).
2. **NUNCA subir de versión ChromaDB.** El `requirements.txt` documenta el porqué:
   - `>= 1.0.x` → backend Rust: HNSW vacío con vectores de 4096 dims, `query()` devuelve 0.
   - `== 0.4.24` → migración rota (columna `topic`, `seq_id` int vs bytes).
   - `== 0.4.14` → **única versión que funciona**.
3. Parche obligatorio `_asegurar_columna_topic()`: añade por SQL las columnas `topic` a
   `collections` y `segments` antes de abrir el cliente. Está duplicado en varios scripts.
4. `requirements.txt` **solo cubre la app**. No lista las dependencias de scrappers y evaluación
   (`ragas`, `pandas`, `openpyxl`, `geopy`, `beautifulsoup4`, `lxml`, `selenium`,
   `undetected-chromedriver`), aunque ya están instaladas en `.venv310` salvo las dos últimas.
   Si se regenera el fichero, tenerlo en cuenta.
5. Chroma escupe `Failed to send telemetry event ...` en cada ejecución. Es ruido inofensivo de la
   0.4.14, no un error.

### Comandos habituales (desde `TFG/`)

```bash
./.venv310/bin/streamlit run app.py
```

```bash
./.venv310/bin/python chat_loop.py
```

```bash
./.venv310/bin/python embeddings/embeddings.py
```

```bash
./.venv310/bin/python diagnostico_chroma.py
```

Pruebas manuales (scripts con `assert`, no pytest). **Ninguna de estas necesita el servidor de
modelos**, así que sirven de red de seguridad rápida antes de tocar nada:

| Script | Qué cubre |
|--------|-----------|
| `test_time_validator.py` | Horarios de apertura y duración, con casos del golden dataset |
| `test_itinerary_formatter.py` | Itinerario → Markdown |
| `test_geo_agente.py` | Detección de tipo (plurales, multipalabra, acentos y negativos) y normalización de entidades — 38 casos |
| `test_validador_itinerario.py` | Invariantes del validador: composición, tipos, alojamiento único, ventana del viaje y paradas rechazadas |

`test_geo_agente.py` es puro; `test_validador_itinerario.py` necesita ChromaDB en local para el
mapa de coordenadas. Los demás (`test_busqueda.py`, `test_geo_retrieval.py`,
`test_chroma_filtro.py`, `test_hnsw.py`, `test_sqlite.py`, `check_schema.py`) sí requieren Chroma
y/o el servidor de embeddings.

---

## 6. Estado actual y trabajo pendiente

> Actualizado el 2026-08-03. Todo el trabajo está fusionado y subido a `main`
> (`6c3807d`); las ramas `rediseno-interfaz` y `mejora-itinerario` ya están contenidas en ella.

### Lo único grande que queda: la EVALUACIÓN

Es lo que pidió el tutor y **no está empezada**. La idea: el conjunto de evaluación debe tener
preguntas respondibles por cada agente y compararse con una búsqueda vectorial simple.

El argumento que hay que defender es que el multi-agente **no** se justifica por dar mejores
respuestas informativas —ahí el nodo `knowledge` *es* búsqueda vectorial y saldrá empate, y así hay
que reportarlo— sino por cubrir consultas que un RAG de un solo paso no puede atender: orden por
distancia física y salida estructurada multi-día.

Diseño acordado (~2 días): 30-40 preguntas a mano (~10-12 por intención; las de `pregunta_libre`
salen gratis muestreando `JSON/conjunto_evaluacion_final.json`), precisión de enrutado del router
(matriz 4×4) y sistema completo contra un *baseline* de RAG ingenuo, con métricas **automáticas sin
juez LLM**: distancia media al punto de referencia para geo, validez estructural para itinerario, y
Hit@k reutilizando `embeddings/recuperacion_final.py` para pregunta libre.

### El validador ya NO es un stub

`agents/validator_agent.py` está implementado y es la pieza central de la arquitectura. Impone por
código las restricciones que el modelo ignora aunque estén en el prompt: máximo dos comidas por día
en franja española, más visitas que comidas, un solo alojamiento para todo el viaje y siempre como
cierre del día, sin paradas repetidas, reprogramación horaria sin solapes. Además completa los días
que el LLM deja a medias con entidades del RAG sin usar, calcula las distancias entre paradas
(tiene que ser aquí: reordena el plan, así que cualquier distancia previa quedaría obsoleta),
respeta la ventana real del viaje ("llego el viernes por la tarde") y no repone las paradas que el
turista acaba de rechazar. Conecta también `services/restricciones_tiempo.py` para rellenar
`advertencia` / `mensaje_horario`.

### Lección transversal (vale para la memoria)

**Apertus-8B imita el formato que ve e ignora las reglas del prompt.** Confirmado tres veces:
las reglas de composición del itinerario, las etiquetas de campo que el agente geo copiaba, y el
planificador contestando en prosa porque tenía sus propias respuestas en el historial (medido: 0/4
con la prosa delante, 4/4 sin ella). En los tres casos la solución fue **cambiar lo que el modelo
ve, no pedírselo en el prompt**. Corolario: lo único que sigue sin resolverse depende justamente de
que obedezca una instrucción (ver más abajo).

### Puntos abiertos (verificados)

- **Sustituir una parada concreta de un itinerario ya generado no funciona.** El modelo responde
  con un itinerario en prosa en vez del JSON y el plan se queda como estaba. En un prompt aislado
  hace la sustitución perfectamente (3/3); con el historial de conversación delante, no. Y ese
  historial hace falta para que "añade también el sábado" siga funcionando: las dos cosas entran en
  conflicto. Documentado en el commit `97bb542` con las vías probadas y por qué se descartó cada una.
- **El agente geo inventa cuando el contexto no le sirve**, en vez de admitir que no lo sabe. El
  nodo `knowledge` sí tiene un repliegue honesto para ese caso; el geo no.
- **`knowledge_agent.py` usa `max_tokens = 4096`**, medido en 4/4 con su prompt actual, pero cerca
  del límite que tumbaba al planificador (ver §4). Si le crece el contexto, es el siguiente
  candidato a fallar por lo mismo.

- **`RAGAS/RAGAS.py` no evalúa la recuperación.** Pasa `retrieved_contexts=[ground_truth]`, es decir,
  le da al juez exactamente el chunk de referencia como contexto recuperado. Por construcción
  precision/recall salen cerca de 1 y lo que se mide es la fiabilidad del juez, no el retriever.
  Además busca `conjunto_evaluacion_final.json` en el cwd, pero el fichero está en `JSON/`.
  Resultados guardados (2.668 muestras, fecha 2026-04-14): GPT-OSS-120b P=0,958 R=0,977 ·
  Gemma-4-E4B P=0,950 R=0,976 · Apertus-8B P=0,747 R=0,852 (Apertus es claramente peor como juez).
- **La evaluación real del retriever es `embeddings/recuperacion_final.py`**: Hit@1/@3/@5 y MRR sobre
  el golden dataset, con reranker opcional (`USE_RERANKER = True`, top10 → top5) y matching por
  Jaccard ≥ 0,85. Es el script que da métricas defendibles en la memoria.
- **`_MODEL_CHAT` duplicado** en 4 agentes, igual que el patrón de instanciar `ChatOpenAI` y el
  parche `topic`. Candidato claro a un `config.py` centralizado.
- **Ficheros pesados versionados en git**: `prompts.txt` (1,9 MB), los `reporte_*.json` (~3,3 MB) y
  `chroma_db2/` (~44 MB). Ya está hecho así; solo tenerlo en cuenta antes de añadir más.
- `print()` de depuración sueltos en `knowledge_agent.py` (marcados como `DEBUG`).

---

## 7. Convenciones del código

- Español en todo: nombres, docstrings, prompts, logs, mensajes de UI.
- Docstrings estilo numpydoc (`Parámetros` / `Retorna`) en los módulos “buenos”
  (`geo_agent.py`, `itinerary_agent.py`, `services/`); otros módulos son más escuetos.
- Logging con prefijo de agente: `logger.info("[GeoAgent] ...")`. Nada de `print` en producción.
- Separadores de sección con `# ---...---` y alineación de `=` en asignaciones por bloques.
- Funciones privadas del módulo con `_` delante.
- Los prompts de sistema son constantes `_SYSTEM_PROMPT_*` a nivel de módulo, con reglas numeradas.
  Incluyen salvaguardas antialucinación explícitas (p. ej. prohibir la "Feria de Abril" en Jaén, o
  forzar horarios españoles: comida 14:00-15:30, cena 21:00-22:30).
- Mensajes de commit: `[NEW]`, `[UPD]`, `[DLT]` + descripción en español.
