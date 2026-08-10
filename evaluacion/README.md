# Marco de evaluación

Qué se mide, con qué se compara y por qué se ha elegido así. Todos los guiones
se lanzan desde la raíz del repositorio.

## La pregunta que hay que responder

El sistema multiagente no se justifica por dar mejores respuestas informativas.
En las preguntas de historia y cultura el nodo `knowledge` **es** una búsqueda
vectorial con un prompt delante, así que ahí saldrá empate y hay que reportarlo
como empate. Se justifica por cubrir dos cosas que un RAG de un solo paso no
puede atender: ordenar por distancia física y devolver un plan estructurado de
varios días.

La evaluación está montada para enseñar exactamente eso, incluido el empate.

## Qué hay

| Fichero | Qué es |
|---|---|
| `preguntas.py` | Las 40 preguntas etiquetadas, diez por intención |
| `baseline_rag.py` | El RAG ingenuo de un solo paso, término de comparación |
| `metricas.py` | Métricas automáticas: menciones fuera de la base, distancia, validez estructural |
| `evaluar_router.py` | Matriz 4x4 de enrutado |
| `evaluar_sistema.py` | El 2x2 completo: dos arquitecturas por dos modelos |
| `resultados/` | Los JSON de cada tanda, con la fecha en el nombre |

Las métricas tienen su propia suite de regresión en la raíz:
`test_metricas_evaluacion.py`, 34 casos que no necesitan el servidor de modelos.

## Cómo se lanza

```bash
./.venv310/Scripts/python.exe -m evaluacion.evaluar_router --modelos apertus grande
```

```bash
./.venv310/Scripts/python.exe -m evaluacion.evaluar_sistema --modelos apertus grande
```

El 2x2 completo son 120 turnos y tarda alrededor de media hora, casi toda en
los itinerarios. Para probar una parte:

```bash
./.venv310/Scripts/python.exe -m evaluacion.evaluar_sistema --intenciones recomendacion_geo
```

## Por qué sin juez LLM

Pedirle a un modelo grande que puntúe las respuestas mide, en buena parte, al
juez. El proyecto ya tiene medido cuánto varía eso: con el mismo conjunto y el
mismo protocolo, GPT-OSS-120b y Gemma dan precisiones alrededor de 0,95 y
Apertus-8B se queda en 0,75. Con esa dispersión, las diferencias pequeñas entre
dos arquitecturas no se distinguen del ruido del juez.

Todo lo que se mide aquí se comprueba contra ChromaDB o contra el reloj:

- **Menciones fuera de la base.** Se extraen los sitios que nombra la respuesta
  y se comprueba si existen entre las entidades indexadas. Cuenta como fuera de
  la base un sitio real de Jaén que no esté indexado, porque desde el punto de
  vista del sistema es igual de infundado.
- **Distancia al punto de referencia.** De los sitios recomendados que se pueden
  situar, cuánto distan de verdad de la zona por la que preguntó el turista.
- **Validez estructural del plan.** Ocho comprobaciones sobre el itinerario: si
  hay plan, si tiene los días pedidos, si todas las paradas llevan hora, si van
  en orden, si las comidas caen en franja española, si no pasan de dos por día,
  si no se repite ninguna parada y si todas existen en la base.
- **Correcciones del validador.** Cuántas cosas ha tenido que arreglar la
  arquitectura de lo que devolvió el modelo. Es la medida directa de cuánto
  compensa el andamiaje al modelo, y se compara entre modelos.

Lo que no miden: si la respuesta es buena. Un plan puede pasar las ocho
comprobaciones y ser aburrido, y una respuesta puede nombrar solo entidades
reales y equivocarse en el dato. Eso último es un fallo documentado de este
modelo —con un chunk que decía "bombardeada en la guerra civil" respondió
"durante la Segunda Guerra Mundial"— y para medirlo hace falta la fidelidad de
RAGAS, que sí necesita juez.

## El 2x2 de modelos

Las cuatro combinaciones son {Apertus-8B, GPT-OSS-120b} x {RAG ingenuo,
multiagente}. No es un ranking: un modelo de 120B le gana a uno de 8B y eso no
defiende ninguna arquitectura. Es una variable de control, y la pregunta que
responde es cuánto pone la arquitectura y cuánto el modelo.

El modelo se cambia con `config.usar_modelo_chat()`, sin tocar código. Ojo con
`max_tokens`: está medido contra Apertus, y con otro modelo habría que
remedirlo.

## Una cosa que apareció montando esto

La recuperación no era reproducible entre ejecuciones. ChromaDB 0.4.14 abre el
índice HNSW con `search_ef` = 10, y hnswlib explora `max(ef, k)` nodos: pidiendo
cinco chunks la exploración es tan estrecha que el resultado depende de cómo
haya quedado el grafo al cargarlo, y el grafo se reconstruye en cada arranque.
Medido con las diez preguntas informativas, seis ejecuciones desde cero:

| Candidatos pedidos | Resultados distintos en 6 ejecuciones | Veces que sale el chunk esperado |
|---|---|---|
| 5 | 5 | 57 de 60 |
| 15 | 5 | 58 de 60 |
| 50 | 2 | 59 de 60 |
| 150 | 1 (idéntico siempre) | 60 de 60 |

El agente geo y el planificador ya pedían 150 por otro motivo —deduplicar y
encontrar entidades con coordenadas—, así que estaban protegidos de casualidad.
El nodo `knowledge` pedía 15 y era el único expuesto; ahora pide 150 también, y
el término de comparación hace lo mismo para que la diferencia entre ambos no
venga de un parámetro del índice.
