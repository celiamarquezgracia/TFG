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
>
> **Nota (2026-08-09):** el proyecto también se trabaja desde **Windows**, en
> `C:\Users\isco_\Desktop\TFG`, donde solo existe la copia del repositorio. Los comandos de este
> fichero usan rutas de Linux (`./.venv310/bin/python`); en Windows el equivalente es
> `./.venv310/Scripts/python.exe`.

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

**Antes de llamar al modelo, el router comprueba una cosa por código**: si ya hay un itinerario con
días y el mensaje trae una expresión de rechazo (`menciona_rechazo`), enruta a `itinerary` sin
consultar al LLM. La señal que le faltaba al modelo no está en el texto —"cámbialo por otro
restaurante" y "recomiéndame otro restaurante" son la misma frase—, sino en el estado. Medido: las
tres formas de pedir una sustitución acababan las tres en `geo`.

### 2.2 Estado compartido (`agents/state.py`)

`AgentState` (TypedDict) es la pizarra del grafo:
`messages` (con reducer `add_messages`), `intencion_detectada`, `destino`, `ubicacion_actual`,
`itinerario_actual` (`{destino, dias:{}}`), `contexto_recuperado`, `candidatos_itinerario`,
`ultimo_tipo_geo`, `ultima_consulta_geo` y `sitios_recomendados`.
Cada nodo devuelve **solo** los campos que modifica.

`ubicacion_actual` lleva `lat`, `lon`, `nombre` y `origen` (`defecto` | `mensaje` | `itinerario`).
**Ya la escriben el agente geo y el validador**; hasta 2026-08-05 no la escribía ningún nodo y se
quedaba con el valor de `estado_inicial()` toda la conversación. El `origen` decide qué se le
cuenta al turista: con `defecto` hay que avisarle de que se ha supuesto el centro, con `mensaje`
no, y con `itinerario` se nombra como "la última parada de tu itinerario".

`candidatos_itinerario` guarda las entidades recuperadas por el planificador en forma estructurada
(`{nombre, tipo, texto}`). El validador las necesita para completar los días que el LLM deja a
medias, corregir tipos mal etiquetados y rellenar descripciones desde el texto original.

`ultimo_tipo_geo`, `ultima_consulta_geo` y `sitios_recomendados` sostienen los seguimientos del
agente geo: heredar el tipo cuando el mensaje no lo dice ("dime otros"), reutilizar la última
consulta con contenido como embedding, y no repetir lo ya enseñado al pedir más opciones.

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
  También expone `normalizar_nombre_entidad()`, `construir_mapa_coordenadas()`,
  `construir_mapa_duraciones()` y `buscar_coordenadas()`. Los candidatos devueltos incluyen
  `lat`/`lon` además de la distancia, porque quien los presenta necesita saber si el tramo salva
  el desnivel del cerro.
- `geo_utils.py` — Haversine, más el **marco geográfico de Jaén** (`dentro_de_jaen`) y el del
  **cerro de Santa Catalina** (`tramo_con_cuesta`). Ver §3 para por qué hacen falta.
- `resolutor_ubicacion.py` — convierte la zona que el turista nombra ("cerca del Parque del
  Bulevar") en coordenadas reales, resolviéndola **contra las entidades ya indexadas**, sin
  geocodificador en tiempo de respuesta ni coordenadas escritas a mano. Dos pasadas: marcadores
  locativos y, si fallan, un barrido del mensaje entero.
- `limpieza_texto.py` — convierte el texto crudo de un chunk en prosa (quita etiquetas de campo,
  listas de Python, campos vacíos) y expone `nombre_presentable()` y `extraer_nombre_entidad()`.
  Lo comparten el agente geo, el validador y la interfaz.
- `formateador_itinerario.py` — itinerario → Markdown con emojis, tiempos de desplazamiento a pie
  (5 km/h) y bloques de advertencia. Además `resumen_itinerario()` —el aviso que emiten los DOS
  nodos con el mismo id para que `add_messages` lo sustituya— y `minutos_libres()`.
- `exportador_pdf.py` — itinerario → PDF con `reportlab`. **No convierte el Markdown**: compone
  desde la misma estructura de datos, porque los emojis del Markdown no existen en las fuentes PDF.
- `restricciones_tiempo.py` — validación de horarios de apertura y duración de actividades.
  Lo usa el validador para rellenar `advertencia` / `mensaje_horario`. **Casi inerte en la
  práctica**: solo 4 entidades tienen horario aprovechable (§3).
- `edicion_itinerario.py` — detecta que el turista quiere cambiar algo de un plan ya generado.
  Lo miran **tres** módulos y por eso vive aquí: el router (para no confundir "cámbialo por otro
  restaurante" con una recomendación), el planificador (para resolver la sustitución sin modelo) y
  el validador (para no reponer lo que se acaba de rechazar). Expone `PALABRAS_RECHAZO`,
  `menciona_rechazo()`, `parada_rechazada()`, `nombres_del_plan()` y `quitar_parada()`.
  `parada_rechazada()` devuelve `None` si el mensaje señala **dos** paradas: es preferible no
  adivinar a quitar la equivocada.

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
- Cada respuesta lleva pie de metadatos (ruta del grafo, nº de fragmentos, latencia). La atribución
  visible es solo esa: el **volcado de los fragmentos en bruto** vive tras un interruptor de la
  barra lateral ("Ver fragmentos recuperados", apagado por defecto), que sigue siendo la prueba
  visible del RAG y hay que poder enseñarlo al defender el trabajo.
  Entre el 2026-08-06 y el 2026-08-09 hubo además una **línea de fuentes con el NOMBRE de las
  entidades** consultadas, sobre el pie. Se retiró por presentación: en las respuestas del
  planificador crecía hasta quince nombres —ocupaba más que la propia respuesta— y repetía lo que
  el itinerario ya nombra parada a parada. Tampoco admitía enlaces (las URL de TripAdvisor de
  restaurantes y hoteles nunca llegaron a los chunks, y los `lugares` no tienen), así que aportaba
  poco más que ruido. **Si se reconsidera, el código está en el historial** (`components/chat.py`,
  `_nombres_de_fuentes` + `_render_fuentes`, y las reglas `.jn-fuentes*` de `styles/main.css`).
- No hay pantalla de bienvenida con botón "Comenzar": el propio estado vacío hace de portada y las
  sugerencias arrancan la conversación.
- Estado de sesión: `estado`, `mensajes`, `pendiente`, `ultima_latencia`. El turno va en dos fases
  (guardar en `pendiente` + `rerun`, luego procesar) para que la pregunta aparezca al instante.
- El panel de itinerario es una línea de tiempo con descripciones, avisos de horario, tramos de
  desplazamiento y **bloques de "tiempo libre"** (huecos de más de una hora, descontado el paseo;
  se calculan al pintar y NO tocan el itinerario). Exporta en **PDF** (`exportador_pdf`) y en
  Markdown (`formatear_itinerario_a_markdown`).
- Todos los tramos dicen **"en línea recta"**, y los que salvan el desnivel del cerro se marcan
  como "mejor en coche" sea cual sea la distancia.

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

### ⚠️ La búsqueda NO es reproducible si se piden pocos candidatos (medido el 2026-08-10)

ChromaDB 0.4.14 abre el índice HNSW con `hnsw:search_ef` = 10, y hnswlib explora `max(ef, k)`
nodos. Pidiendo cinco chunks la exploración es tan estrecha que **el resultado depende de cómo haya
quedado el grafo al cargarlo — y el grafo se reconstruye en cada arranque**, así que la misma
pregunta devuelve cosas distintas en ejecuciones distintas. (De ahí también que
`chroma_db2/.../length.bin` aparezca modificado en `git status` cada dos por tres.)

Medido con las diez preguntas informativas del conjunto de evaluación, seis ejecuciones desde cero,
quedándose siempre con los cinco primeros:

| Candidatos pedidos | Resultados distintos en 6 ejecuciones | Sale el chunk esperado |
|--------------------|---------------------------------------|------------------------|
| 5   | 5 | 57 de 60 |
| 15  | 5 | 58 de 60 |
| 50  | 2 | 59 de 60 |
| 150 | **1 (idéntico siempre)** | **60 de 60** |

El agente geo y el planificador ya pedían 150 por otro motivo —deduplicar y encontrar entidades con
coordenadas—, así que estaban protegidos de casualidad. `knowledge_agent.py` pedía 15 y era el
único expuesto; **desde el 2026-08-10 pide 150 también**.

Esto le da un segundo argumento a la bolsa grande, y conviene contarlo en la memoria: no es solo
para tener más candidatos entre los que elegir, es que **con pocos la búsqueda ni siquiera encuentra
lo que hay**.

### 3.1 Calidad real de los datos (medido el 2026-08-09)

Esto condiciona **lo que el sistema puede prometer**, y buena parte del código existe para
sortearlo. Celia decidió **no tocar los datos**, así que todo se mitiga por código.

| Problema | Cifra | Cómo se sortea |
|---|---|---|
| Entidades con coordenadas fuera de Jaén | **12** (4 son errores reales de sitios de la ciudad) | `dentro_de_jaen()`: se tratan como si no tuvieran coordenadas |
| Mismo sitio indexado con varios nombres | 4 grupos en el mismo punto exacto | Deduplicación por posición (50 m), **solo para `lugar`** |
| Lugares con duración de visita | **35 de 79** | Valor por defecto: 20 min a espacios abiertos, 90 al resto |
| Lugares con horario aprovechable | **4 de 78** | Nada: el aviso de horario casi nunca salta |
| Entradas de tipo `lugar` que NO son lugares | **18** ("Ocio", "Calles que ver", "Semana Santa"…) | Solo 1 la caza `_es_ruido_lugar`; el resto pasan |
| URLs de origen en los chunks | **0** (existen en el JSON: 66 restaurantes, 19 hoteles) | Las fuentes se citan por nombre |

Cuatro coordenadas concretas están mal y son sitios del centro: **Plaza de la Constitución**
(a 35 km), **Fuente de la Magdalena**, **Plaza de la Merced** y **Antiguo Hospital San Juan de
Dios** (cae en Córdoba). Arreglarlas exige editar el JSON y reindexar.

**El cerro de Santa Catalina rompe la distancia geodésica.** El Castillo está a 876 m en línea
recta de la Catedral, pero con ~200 m de desnivel y una carretera de curvas: "unos 11 minutos a
pie" es falso. `geo_utils` delimita el cerro y marca esos tramos como "mejor en coche". **No es un
cálculo de rutas**: es un parche acotado al único accidente que rompe la aproximación en Jaén. El
estado del arte de la memoria ya describe este problema y propone OSRM; el código no lo implementa.

---

## 4. Modelos e infraestructura

Todo va contra endpoints OpenAI-compatible externos. Variables en `TFG/.env`:

| Variable | Uso |
|----------|-----|
| `URL_ALEMANIA` + `TOKEN` | Servidor alemán: LLM de chat y embeddings |
| `URL_UJA` + `TOKEN_UJA`  | Servidor de la UJA: reranker Qwen3 y juez Gemma |

- **LLM principal**: `"15 - Apertus-8B-Instruct-2509 - A new swiss model from September 2025"`
  (el nombre largo **es** el id del modelo). Desde el 2026-08-10 vive en un solo sitio,
  **`config.py`**, y ya no está duplicado en los cuatro agentes. Se cambia de dos formas:
  con la variable de entorno `MODELO_CHAT` (para lanzar la app entera contra otro modelo) o con
  `config.usar_modelo_chat()` en caliente (lo que usan los guiones de evaluación para recorrer
  varios modelos sin volver a levantar ChromaDB). Los agentes leen el modelo al instanciar el LLM,
  no al importarse. `config.crear_llm_chat()` es además la fábrica común: pone modelo y
  credenciales, y `max_retries=0` por defecto.
- **Embeddings**: `alias-qwen3-8b-embeddings` (4096 dims).
- **Reranker** (solo en evaluación): `Qwen3-Reranker-0.6B` vía endpoint `/score` de la UJA.
- Temperaturas: router 0 · conversación 0.7 · knowledge/geo 0.2 · itinerario 0.1.

### ⚠️ Límite de `max_tokens` (medido, no suponer)

**El tope depende del modelo, y por motivos opuestos.** Medido con el prompt del planificador
(~8.600 caracteres), tres peticiones por valor:

| `max_tokens` | Apertus-8B | GPT-OSS-120b |
|--------------|------------|--------------|
| 1500 | **3/3** | — |
| 2500 | **3/3** | 2/3 |
| 4000 | 1/3 | **3/3** |
| 6000 | 0/3 | **3/3** |
| 8000 | — | **3/3** |

A Apertus el despliegue le **rechaza la petición de entrada** cuando el tope es alto: devuelve un
error del servidor **en 0,1-0,3 s** que el proxy disfraza de `502 Proxy Error - Error reading from
remote server`, y parece una caída de infraestructura sin serlo. Al modelo grande no le rechazan
nada: **no le cabe la respuesta**, el JSON sale cortado y no se puede leer. Por eso a uno hay que
bajarle el número y al otro subírselo.

El valor vive en `config.tope_planificador()`, con la tabla por modelo; un modelo sin medir usa el
conservador (2500). Un itinerario de Apertus ocupa entre 690 y 1.500 tokens de salida. **Si hace
falta más longitud con ese modelo, hay que generar por partes en varias llamadas.**

**Ojo con el diagnóstico del modelo grande**: subir de 4000 NO arregla su plan de cuatro días. Con
4000, 8000 y 12000 falla una de cada tres, y ampliar el plazo de espera de 60 s a 150 s tampoco lo
cambia (2/3 en los dos casos). Lo que devuelve en esos fallos es una **respuesta vacía**, no un JSON
truncado — el agente distingue los dos casos en el log. Es del modelo: Apertus entregó plan en las
diez peticiones del conjunto de evaluación.

Los clientes van con `max_retries=0` (lo pone la fábrica de `config.py`): con los reintentos
internos activos se multiplicaban con los propios (3 × 3 = 9 peticiones) y un turno fallido llegó a
durar 435 s.

El endpoint tiene también un **limitador de ráfagas** (`429 Too Many Requests`), y muerde de verdad:
en la primera tanda de evaluación el RAG de comparación —que contesta en 2-4 s, mucho más rápido que
un turno del grafo— agotó el cupo en la pregunta 11 y se llevó por delante los veinte turnos
siguientes. Al lanzar pruebas en serie hay que espaciarlas **cuatro segundos**, no uno.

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
   **`reportlab` sí está en `requirements.txt`** (2026-08-09): la usa la exportación del itinerario
   a PDF. Se eligió frente a weasyprint y wkhtmltopdf porque no necesita binarios externos, y
   frente a fpdf2 porque sus fuentes cubren el símbolo del euro.
   **`pypdf` está instalada pero NO en requirements**: se añadió solo para leer PDF durante una
   sesión de trabajo; la aplicación no la usa.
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
| `test_geo_agente.py` | Tipo de entidad, normalización, extracción y resolución de la zona de referencia, coordenadas corruptas, herencia de tipo y peticiones de continuación — **105 casos** |
| `test_validador_itinerario.py` | Invariantes del validador, en **12 bloques**: composición, tipos, alojamiento, ventana del viaje, paradas rechazadas, reordenación por ruta, deduplicación por posición, duración por parada, cuesta del cerro, reloj de 12 horas, días nombrados y sustitución de paradas |
| `test_metricas_evaluacion.py` | Las métricas de la evaluación: extracción de nombres de sitios, correspondencia con las entidades indexadas, reconstrucción del plan desde el texto y validez estructural — **35 casos** |

`test_geo_agente.py` necesita ChromaDB en local a partir del bloque 6;
`test_validador_itinerario.py` lo necesita para los mapas de coordenadas y duraciones, y
`test_metricas_evaluacion.py` para el inventario de entidades. Los demás
(`test_busqueda.py`, `test_geo_retrieval.py`, `test_chroma_filtro.py`, `test_hnsw.py`,
`test_sqlite.py`, `check_schema.py`) sí requieren Chroma y/o el servidor de embeddings.

---

## 6. Estado actual y trabajo pendiente

> Actualizado el **2026-08-10**. Todo fusionado y subido a `main`. Las ramas
> `rediseno-interfaz`, `mejora-itinerario`, `punto-referencia-geo`, `navegacion-indexada` y
> `arreglo-respuesta-itinerario` ya están contenidas en ella.
>
> **Sin fusionar**: `evaluacion-multiagente`, con el marco de evaluación y `config.py`.

### La edición del itinerario (2026-08-10)

Cuatro arreglos encadenados, todos salidos de probar la aplicación a mano. El hilo del que se tiró
fue "le digo que cambie un restaurante y no me hace caso".

1. **El chat devolvía la propia petición del turista** (`e89a446`). El aviso del itinerario lleva un
   id fijo para que el validador sustituya al del planificador, y `add_messages` sustituye el
   mensaje **en la posición que ya ocupaba**. Así que desde el segundo turno de plan el historial
   acaba en la pregunta, y `app.py` cogía `messages[-1]`. El itinerario sí cambiaba en el panel,
   pero el chat repetía lo que acababas de escribir. Ahora se busca hacia atrás el último
   `AIMessage`. **Es una trampa a recordar**: con id fijo, el último mensaje de la lista no es la
   respuesta.
2. **Sustituir una parada** (`5240a40`). Ver "Puntos abiertos".
3. **La ventana del viaje se perdía al editar** (`bf23001`). `_detectar_llegada_y_salida` solo leía
   el último mensaje, y el de una edición no habla de horas: el viernes volvía a empezar a las 09:00
   y el plan pasaba de 10 paradas a 16. Ahora se recorre toda la conversación hacia atrás y cada
   extremo se queda con la mención más reciente.
4. **La hora escrita con letra** (`315a994`). "A las seis de la tarde" no se detectaba y "a las 6"
   sí: el patrón solo miraba dígitos y las franjas solo "por la tarde", no "de la tarde". Ahora se
   admiten las horas de "una" a "doce", "y media", "y cuarto" y las dos preposiciones.

### Qué se hizo entre el 2026-08-05 y el 2026-08-09

Tres tandas de trabajo, todas sobre el agente geo y el itinerario. El detalle de cada decisión y
sus mediciones está en los mensajes de commit, que son largos a propósito.

1. **El punto de referencia** (`264ea89`). `ubicacion_actual` no la escribía nadie, así que
   "dónde comer cerca del Parque del Bulevar" devolvía los restaurantes de la Catedral —a 2,25 km—
   con sus distancias reales al centro. Se añade `resolutor_ubicacion.py`, el pool geo sube de 15 a
   150, el tipo se hereda entre turnos, hay paginación real para "dime otros" y el LLM deja de ver
   sus propias respuestas.
2. **Presentación** (`f8b6339`). Fuentes por nombre, limpieza de texto compartida en `services/`.
3. **El itinerario** (`b87d23b`, `30ef3f1`, `413af4e`, `bc1f5b9`, `2ae1362`, `23d3183`, `6fef997`).
   Navegación indexada, deduplicación por posición, duraciones reales, tiempo libre, cuesta del
   cerro, cupo dinámico de paradas, reloj de 12 horas, días nombrados y exportación a PDF.

### Decisiones de Celia que hay que respetar

No son limitaciones técnicas: son elecciones suyas, y conviene no "arreglarlas" por iniciativa
propia en una sesión futura.

- **No se tocan los datos.** Ni las 4 coordenadas erróneas, ni los horarios que faltan, ni las
  duraciones. Todo se mitiga por código.
- **La etiqueta `Horario:` se deja salir** en las descripciones. Se probó a quitarla y se decidió
  revertirlo: el campo indica de dónde sale el dato.
- **Los 30 minutos fijos de traslado se quedan**, aunque estén medidos como irreales (mediana real
  9 min; sobra tiempo en el 83 % de los tramos y falta en el 17 %).
- **El tope de paradas es 5**, elegido por confort tras ver la tabla de 4/5/6/8.
- **El nodo `knowledge` busca SOLO en `tipo='lugar'`, y así se queda.** No es un descuido ni un
  valor por defecto que nadie revisó: sin el filtro, la recuperación se degradaba y el modelo
  alucinaba. Caso concreto que lo motivó: pidiendo información de la Catedral, el primer documento
  recuperado era un restaurante o un hotel. Los chunks de restaurantes y hoteles son casi la mitad
  de la base (245 de 550) y están llenos de nombres de sitios, así que con una consulta corta se
  cuelan por encima del monumento por el que se preguntaba.

  **El precio está medido** (evaluación del 2026-08-10): una pregunta por los servicios de un hotel
  o las características de un restaurante no puede recuperar nunca su chunk desde este nodo, y por
  eso el multiagente saca 0,80 de acierto de recuperación frente al 1,00 del RAG sin filtro. Es un
  compromiso consciente: se pierde eso a cambio de que las preguntas por monumentos —el uso real
  del asistente— recuperen bien.

  **Cuidado con el argumento fácil**: que el RAG ingenuo sacara 1,00 sin filtrar NO prueba que el
  filtro sobre. Las diez preguntas informativas del conjunto vienen del golden dataset y son largas
  y explícitas ("¿qué tesoros religiosos y elementos arquitectónicos destacados se pueden encontrar
  en la Catedral de Jaén?"); con una consulta así el chunk correcto gana aunque compita con toda la
  base. El caso que rompía es el contrario, la consulta corta y vaga, y ese NO está en el conjunto.

  **Medido con consultas cortas** (2026-08-10). Quince consultas de dos o tres palabras contra la
  misma llamada que hace el nodo (modo semántico, umbral 0,35, bolsa de 150, cinco resultados),
  una vez tal cual y otra quitando solo la cláusula `where`. Es una medición del PASO DE
  RECUPERACIÓN, sin modelo de por medio:

  |  | Con filtro | Sin filtro |
  |---|---|---|
  | Chunks de restaurante u hotel, de 75 huecos | **0** | **56** (75 %) |
  | Consultas cuyo primer documento es restaurante u hotel | 0 de 15 | **7 de 15** |
  | El sitio buscado sale el primero | **7 de 11** | 4 de 11 |
  | El sitio buscado sale entre los cinco | **8 de 11** | 6 de 11 |

  Con `"la catedral"` y sin filtro salen primero Grazie Mille y El Biscúter, y la Catedral cae al
  tercer puesto. Con `"el castillo"` y con `"monumentos"`, **los cinco documentos son
  restaurantes** y el monumento desaparece. Con `"baños árabes"`, el primero es Malak.

  **La causa está en las puntuaciones**: los chunks de restaurante puntúan 0,49-0,56 y los de
  lugar 0,40-0,50. Son listas de características ("Mediterránea, Española, Almuerzo, Cena, acepta
  tarjetas...") y resultan **genéricamente parecidos a cualquier consulta corta**; no es que sean
  relevantes, es que ganan por acumulación, porque son 192 de los 550 y se parecen todos entre sí.
  En cuanto la consulta se alarga el efecto desaparece: con `"qué ver en Jaén"` las dos listas
  salen **idénticas** y con `"historia de Jaén"` solo se cuela uno.

  Esto es, además, **el respaldo numérico de que el motor sea híbrido y no puramente semántico**,
  que es como lo describe la memoria sin cifras hasta ahora. Quitar la parte no semántica convierte
  en ruido tres cuartas partes de lo recuperado.

  Un matiz honesto: el filtro no lo arregla todo. Con `"qué visitar"` el primer resultado es
  "Seguro de viaje Civitatis", una de las 18 entradas etiquetadas como `lugar` que no lo son (§3.1).
  Ese es el problema de la calidad del dato y va por separado.

### La EVALUACIÓN, hecha (2026-08-10)

Era lo que pidió el tutor y lo único grande que faltaba. Está en **`evaluacion/`**, con su
`README.md` explicando el diseño, y las métricas tienen suite propia
(`test_metricas_evaluacion.py`, 35 casos). Los JSON de cada tanda quedan en
`evaluacion/resultados/`.

| Fichero | Qué es |
|---|---|
| `preguntas.py` | 40 preguntas etiquetadas, diez por intención |
| `baseline_rag.py` | El RAG ingenuo de un solo paso, término de comparación |
| `metricas.py` | Menciones fuera de la base, distancia real, validez estructural |
| `evaluar_router.py` | Matriz 4×4 de enrutado |
| `evaluar_sistema.py` | El 2×2: dos arquitecturas × dos modelos |

Las de `pregunta_libre` salen de `JSON/conjunto_evaluacion_final.json` filtrando las que preguntan
por hechos y no por sitios cercanos; las otras treinta están escritas a mano, porque de un chunk no
sale "planifícame el sábado".

**Resultados de la tanda final** (120 turnos, ningún error; `sistema_20260810_1810.json`):

Router — Apertus-8B **38/40** (0,950), GPT-OSS-120b **39/40** (0,975). Los tres fallos son el mismo
caso ya conocido: `pregunta_libre` enviada a `geo`.

| Recomendación geo | Distancia media | Preguntas medibles | Aciertos de tipo |
|---|---|---|---|
| Apertus / RAG ingenuo | 1,743 km | 9/10 | 0,88 |
| Apertus / multiagente | **0,294 km** | 10/10 | **0,96** |
| GPT-OSS-120b / RAG ingenuo | 1,141 km | 6/10 | 0,70 |
| GPT-OSS-120b / multiagente | **0,285 km** | 10/10 | **0,96** |

| Itinerario | Validez estructural | Días correctos | Paradas que existen | Correcciones |
|---|---|---|---|---|
| Apertus / RAG ingenuo | 0,24 | 0,30 | 0,10 | — |
| Apertus / multiagente | **0,99** | 0,90 | **1,00** | 5,8 |
| GPT-OSS-120b / RAG ingenuo | 0,72 | 0,80 | 0,00 | — |
| GPT-OSS-120b / multiagente | **0,89** | 0,80 | **0,90** | 4,5 |

**Lo que hay que contar de aquí**, en este orden:

1. **Apertus CON la arquitectura queda mejor que el modelo de 120B sin ella**, en las dos cosas que
   la justifican: 0,294 km frente a 1,141 km, y validez 0,99 frente a 0,72. Es la respuesta a
   "cuánto pone la arquitectura y cuánto el modelo".
2. **El RAG ingenuo escribe planes con buena pinta cuyas paradas no existen**: 0,10 y 0,00 de
   paradas respaldadas por la base, frente a 1,00 y 0,90.
3. **En pregunta libre no sale empate: sale peor**, y es el precio de una decisión, no un fallo.
   Acierto de recuperación 1,00 en el RAG ingenuo y 0,80 en el multiagente, con los dos modelos.
   La causa está localizada: el nodo `knowledge` filtra por `tipo='lugar'` **a propósito**, porque
   sin el filtro alucinaba y devolvía un restaurante como primer documento al preguntar por la
   Catedral (ver "Decisiones de Celia"). Se cuenta como compromiso consciente y ahora cuantificado:
   se pierde poder contestar por los servicios de un hotel a cambio de recuperar bien en el uso
   principal. **No proponer quitarlo.**
4. **El validador aplica 5,8 correcciones por plan con Apertus y 4,5 con el modelo grande.** Mide
   directamente cuánto compensa el andamiaje al modelo.
5. **El modelo grande no es más fiable en lo frágil**: devuelve una respuesta VACÍA en unos tres de
   cada diez planes largos, y no es el tope ni el plazo (§4). Apertus entregó los diez. El
   andamiaje está afinado alrededor de Apertus y cambiar de modelo no lo mejora solo.

**Métricas, todas sin juez.** Pedirle a un modelo que puntúe mide en buena parte al juez, y eso ya
está medido en este proyecto: con el mismo conjunto, GPT-OSS-120b y Gemma rondan 0,95 de precisión y
Apertus-8B se queda en 0,75.

Al leer las menciones fuera de la base hay que decir qué son: nombres de sitios que **no están
indexados**, aunque existan en Jaén (`Museo Catedralicio`, `Iglesia de San Lorenzo`,
`Mesón Despeñaperros`). Desde el punto de vista del sistema son igual de infundados.

Dos trampas de medición que costaron dos tandas y conviene no repetir:

- **Nombrar el sitio de referencia no es recomendarlo.** Preguntando qué visitar cerca del Museo
  Íbero, el RAG ingenuo contestaba hablando del propio Museo Íbero: cero kilómetros, la
  recomendación aparentemente más certera posible. Pasaba en cuatro de las diez. Ahora se descarta,
  y por eso la tabla trae la columna de sobre cuántas preguntas está calculada cada media.
- **Dos preguntas geográficas no medían nada**: usaban como referencia el barrio de la Magdalena y
  la Judería, que están indexados y el sistema resuelve, pero no tienen coordenadas.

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

**Apertus-8B imita el formato que ve e ignora las reglas del prompt.** Confirmado muchas veces:
las reglas de composición del itinerario, las etiquetas de campo que el agente geo copiaba, y el
planificador contestando en prosa porque tenía sus propias respuestas en el historial (medido: 0/4
con la prosa delante, 4/4 sin ella). La solución fue siempre **cambiar lo que el modelo ve, no
pedírselo en el prompt**.

Tres corolarios más, aprendidos en agosto de 2026 y todos con caso reproducible:

- **La negación en el prompt sale al revés.** Al pedirle "dame otros, distintos de los que ya me
  has recomendado", el modelo —que ya no ve sus respuestas anteriores— dio por hecho que lo
  anterior era el CONTEXTO que tenía delante y se inventó nombres para no repetirlo. En positivo
  ("recomiéndame X cerca de Y") funciona. **Descartar lo ya visto es trabajo del código**, no del
  prompt.
- **Los mensajes conversacionales cortos lo descarrilan.** "Dime otros" o "centro histórico" no
  piden nada por sí solos: el modelo se pone a describir el barrio o a inventar. Se reescriben por
  código como una petición explícita antes de enseñárselos.
- **Reescribe datos que tiene delante correctos.** Con un chunk que dice "bombardeada en la guerra
  civil", respondió "durante la Segunda Guerra Mundial". No inventa un sitio: cambia un hecho. Es
  el tipo de fallo que mide la fidelidad de RAGAS y hay un caso reproducible.

### Puntos abiertos (verificados)

- ~~Sustituir una parada concreta de un itinerario ya generado no funciona~~ — **resuelto**
  (2026-08-10). Se dejó de pedírselo al modelo. Eran dos fallos encadenados: el router mandaba
  "cambia X por otro restaurante" al agente **geo** (3 de 3 formas de pedirlo), y cuando llegaba al
  planificador el modelo contestaba en prosa y el turno moría a los 48 s. Ahora el router mira si
  hay un plan abierto y el planificador retira la parada por código; el hueco lo rellena el
  validador, que ya sabía hacerlo. 48 s → 1,7 s.
  **Lo que sigue sin funcionar es elegir el sustituto**: "cámbialo por La Maestra" quita La Espuela,
  pero quién entra en su lugar lo decide el validador. El intento de que el modelo hiciera la
  sustitución completa está documentado en `97bb542`.
- ~~El agente geo inventa cuando el contexto no le sirve~~ — **resuelto** (2026-08-05). Tenía dos
  causas: el tipo caía a `lugar` en los seguimientos y le llegaban monumentos cuando se le pedían
  restaurantes, y veía sus propias respuestas anteriores. Ahora hereda el tipo, tiene repliegues
  honestos y solo ve los mensajes del turista.
- **`knowledge_agent.py` usa `max_tokens = 4096`**, medido en 4/4 con su prompt actual, pero cerca
  del límite que tumbaba al planificador (ver §4). Si le crece el contexto, es el siguiente
  candidato a fallar por lo mismo.
- ~~El agente geo no fija `max_retries=0`~~ — **resuelto** (2026-08-10). Lo pone ahora la fábrica
  de `config.py` para todos los nodos.
- **El router manda a `geo` mensajes que no son peticiones de recomendación** ("¿te puedo dar un
  restaurante como referencia?"), y `geo` solo sabe recomendar, así que responde con una lista.
  Arreglarlo toca el router, que afecta a los cuatro nodos.
- **La densidad del plan se limita por número de paradas, no por horas de visita.** Cinco paradas
  son hora y media si son plazas y ocho horas si son museos, así que el esfuerzo real del turista
  sigue descontrolado. Está anotado en el código. Limitar por tiempo de visita, y reservar un
  margen sin programar, es la mejora pendiente más clara del itinerario.
- **El reparto llena la mañana antes que la tarde**, así que los días de visitas cortas terminan
  pronto y dejan un salto hasta la cena. Se nombra como "tiempo libre" en vez de equilibrarlo.

- **`RAGAS/RAGAS.py` no evalúa la recuperación.** Pasa `retrieved_contexts=[ground_truth]`, es decir,
  le da al juez exactamente el chunk de referencia como contexto recuperado. Por construcción
  precision/recall salen cerca de 1 y lo que se mide es la fiabilidad del juez, no el retriever.
  Además busca `conjunto_evaluacion_final.json` en el cwd, pero el fichero está en `JSON/`.
  Resultados guardados (2.668 muestras, fecha 2026-04-14): GPT-OSS-120b P=0,958 R=0,977 ·
  Gemma-4-E4B P=0,950 R=0,976 · Apertus-8B P=0,747 R=0,852 (Apertus es claramente peor como juez).
- **La evaluación real del retriever es `embeddings/recuperacion_final.py`**: Hit@1/@3/@5 y MRR sobre
  el golden dataset, con reranker opcional (`USE_RERANKER = True`, top10 → top5) y matching por
  Jaccard ≥ 0,85. Es el script que da métricas defendibles en la memoria.
- ~~`_MODEL_CHAT` duplicado en 4 agentes~~ — **resuelto** (2026-08-10): `config.py`. Lo que sigue
  duplicado es el parche `topic`, en `motor_busqueda_geo.py` y en cuatro guiones sueltos.
- **Ficheros pesados versionados en git**: `prompts.txt` (1,9 MB), los `reporte_*.json` (~3,3 MB) y
  `chroma_db2/` (~44 MB). Ya está hecho así; solo tenerlo en cuenta antes de añadir más.
- ~~`print()` de depuración en `knowledge_agent.py`~~ — **resuelto** (2026-08-10): pasan a
  `logger.debug`.

### La memoria del TFG (Overleaf) — estado al 2026-08-09

La memoria se escribe en **Overleaf** y NO está en este repositorio. Para trabajarla hay que
descargarla (Menu → Download → Source) y descomprimirla. **Aviso**: dos ficheros llevan `:` en el
nombre (`Diseño/Implementación del marco de evaluación: RAGAS.tex`) y Windows no lo admite —
al extraerlos hay que sanear el nombre, y entonces los `\input{}` que los llaman dejan de casar en
local (en Overleaf siguen bien).

**Estado: hay dos huecos grandes y varias cosas desactualizadas.**

- **No hay ninguna sección sobre los agentes.** Los capítulos de Diseño e Implementación cubren
  datos, base vectorial, RAGAS, motor híbrido, restricciones de tiempo y formateador. El grafo, el
  router, los cuatro nodos, el estado compartido y la interfaz **no están escritos**, pese a que el
  título es "mediante RAG Agéntico". `Capitulos/Integracion.tex` está **vacío**.
- **`Diseño del motor de recuperacion geo-semantica.tex` se corrigió** (2026-08-09) pero **no se ha
  subido a Overleaf**: la copia editada quedó en `Downloads`. Se actualizó el mecanismo de
  ubicación (de futuro a implementado), se quitó la Plaza de la Constitución como punto por
  defecto y se documentó el pool de 150 con su medición.
- **`Implementación del motor de búsqueda híbrido.tex`** igual: documenta `top_k_candidatos` y la
  medición. Tampoco subido.
- **Falta decir que la distancia es en línea recta.** El estado del arte (§"Cálculo de Rutas y
  Logística Urbana") describe el problema con precisión y usa el ejemplo Catedral→Castillo, pero el
  capítulo de implementación habla de la velocidad de 5 km/h sin mencionar que la distancia es
  geodésica. Acordado escribirlo como **decisión justificada** (reproducibilidad y cero
  dependencias de red) con la limitación medida y OSRM como trabajo futuro. **Sin escribir.**
- La sección de restricciones de tiempo describe un subsistema que **se dispara con 4 de 78
  monumentos**. Conviene decirlo.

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
- **Las constantes llevan el porqué y la medición**, no solo el valor. El pool de 150, el tope de
  5 paradas, los 50 m de deduplicación y el umbral de 60 minutos de tiempo libre traen en el
  comentario la tabla que los justifica. Si se cambia un número, se cambia también su medición.
- **Cada arreglo lleva su caso de regresión.** Las suites son scripts con `assert` y salida
  legible, no pytest, y se ejecutan sin el servidor de modelos. Antes de dar algo por bueno, se
  reproduce el fallo, se mide y se añade el caso.

### Cómo verificar antes de commitear

Las cuatro suites tardan segundos y no necesitan red:

```bash
for t in test_validador_itinerario.py test_geo_agente.py test_itinerary_formatter.py test_time_validator.py test_metricas_evaluacion.py; do ./.venv310/Scripts/python.exe $t; done
```

Si se separan cambios en varios commits, **no trocear el diff por hunks**: se probó y reordenó el
código hasta dejar un commit que no compilaba. Lo que funciona es partir del estado final ya
verificado e ir quitando por texto los bloques de los cambios posteriores, comprobando cada estado
antes de commitearlo. Y para asegurarse de verdad, `git worktree add` de cada commit y ejecutar las
suites sobre él.
