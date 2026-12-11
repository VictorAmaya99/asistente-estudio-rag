# Asistente de estudio RAG (PDF -> chat con citas)

**Demo online / Live demo:** https://asistente-estudio-rag-zbjjdke3z6xsmpzolwhiy3.streamlit.app

## English summary

Upload a PDF and chat with it. Every answer cites the **source page** (`[p. N]`),
and the app shows the full text of each cited page so you can check the claim yourself.

- **Pipeline:** `pypdf` (page-by-page extraction) -> chunking that never crosses pages
  -> local embeddings (`all-MiniLM-L6-v2`, 384 dims) -> FAISS cosine search
  -> Groq LLM (`openai/gpt-oss-20b`) answering from the retrieved chunks only.
- **Cost:** zero. Embeddings run locally on CPU; Groq is used on its free tier.
- **Demo book:** *Facundo* by Sarmiento (public domain, from Wikisource).
- **Known limits:** no OCR (scanned PDFs and images are not searchable); "page" means the
  physical position in the PDF, not the printed page number; an answer can contain a
  detail the cited text does not support, even when the citation itself is correct.
- **Run locally:** see "Cómo correrlo en local" below (Python 3.13, a free Groq API key).

## Qué hace

Subís un PDF con texto seleccionable, la app lo indexa en memoria y chateás con su contenido.
Cada respuesta cita la página de donde sale la información, y la app muestra el texto
completo de las páginas citadas para que puedas comprobarlo.

Libro de ejemplo de la demo: *Facundo*, de Sarmiento (dominio público, de Wikisource).

## Cómo funciona

~~~
PDF -> texto por página -> chunks (800 car., solapamiento 100, ninguno cruza páginas)
    -> embeddings locales (384 dims, normalizados) -> índice FAISS (IndexFlatIP = coseno)
    -> pregunta -> 6 fragmentos más parecidos -> Groq responde con citas [p. N]
~~~

- El código separa las citas válidas (páginas que realmente estaban entre los fragmentos
  recuperados) de las que el modelo citó sin haberlas recibido, y estas últimas se quitan.
- El índice vive en la sesión de Streamlit; al cambiar o quitar el PDF se borra todo,
  incluido el historial.
- No hay puntaje mínimo de similitud: las preguntas ajenas al documento puntúan casi igual
  que las pertinentes. En su lugar, el prompt le indica al modelo que no invente.

## Stack

| Componente | Versión | Uso |
|---|---|---|
| streamlit | 1.68.0 | Interfaz (carga de PDF y chat) |
| pypdf | 7.2.0 | Lectura del PDF página por página |
| langchain-text-splitters | 1.2.0 | División en chunks con metadatos |
| sentence-transformers | 6.3.0 | Embeddings locales (all-MiniLM-L6-v2) |
| faiss-cpu | 1.16.1 | Búsqueda por similitud |
| groq | 1.7.0 | LLM (openai/gpt-oss-20b) |
| python-dotenv | 1.2.4 | Variables de entorno desde .env |

Probado con Python 3.13.7.

## Cómo correrlo en local

Necesitás una API key gratuita de Groq (https://console.groq.com, sección API Keys).

~~~bash
git clone https://github.com/VictorAmaya99/asistente-estudio-rag.git
cd asistente-estudio-rag
python -m venv .venv
source .venv/Scripts/activate    # Windows (Git Bash). En Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env             # y reemplazá el valor por tu key real
streamlit run app.py
~~~

La primera ejecución descarga el modelo de embeddings desde Hugging Face.
El archivo `.env` está en `.gitignore`: nunca se sube.

Pruebas por consola (hacen llamadas reales a Groq):

~~~bash
python -m pruebas.probar_modulos [ruta_pdf]
python -m pruebas.medir_rendimiento [ruta_pdf]   # requiere: pip install psutil (no está en requirements.txt)
~~~

## Despliegue en Streamlit Community Cloud

1. Repo en GitHub (público), rama `main`, archivo principal `app.py`.
2. En **Advanced settings > Secrets**, pegar (con tu key real):

~~~toml
GROQ_API_KEY = "tu_key_aqui"
~~~

3. Los secretos de primer nivel también quedan como variable de entorno, que es de donde
   `rag/rag_chain.py` lee la key.

El formato de ejemplo está en `.streamlit/secrets.toml.example`. Las apps sin tráfico
durante 12 horas se duermen, así que el primer acceso después de ese tiempo tarda en
arrancar.

## Rendimiento medido

Medido en una máquina Windows con CPU (sin GPU), con el modelo ya descargado, fuera de
Streamlit y en una sola corrida, con *Facundo* (156 páginas, 867 chunks):

| Etapa | Tiempo |
|---|---|
| Cargar PDF | 4.3 s |
| Dividir en chunks | 0.01 s |
| Cargar modelo de embeddings | 1.4 s |
| Vectorizar 867 chunks | 32.1 s |
| Armar índice FAISS | ~0 s |
| **Total para procesar el PDF** (sin imports) | **37.8 s** |
| Respuesta (promedio de 3 preguntas) | 0.79 s |

Casi todo el tiempo de una respuesta es la llamada a Groq; la búsqueda vectorial tarda
alrededor de 1 ms. Memoria del proceso: 691 MB al final, con un pico de 816 MB (sin contar
el consumo propio de Streamlit). En la nube la indexación tardó algo más que en local; ese
tiempo no se midió.

## Estructura

~~~
app.py                      Interfaz de Streamlit
rag/
  pdf_loader.py             PDF -> [(página, texto)]
  chunker.py                Texto -> chunks con número de página
  embedder.py               Chunks y consultas -> vectores
  vector_store.py           Índice FAISS y búsqueda
  rag_chain.py              Prompt, llamada a Groq y control de citas
pruebas/
  probar_modulos.py         Prueba de punta a punta por consola
  medir_rendimiento.py      Tiempos y memoria por etapa
~~~

## Limitaciones

- **Sin OCR:** los PDF escaneados y las imágenes o diagramas no se consultan. Hace falta un
  PDF con texto seleccionable.
- **Número de página:** es la posición física en el PDF, que puede diferir del número impreso
  en el libro.
- **Fidelidad:** una cita correcta no garantiza que toda la frase esté respaldada. Algunas
  respuestas agregan detalles que el texto citado no dice. Por eso la app muestra la página
  completa: conviene comprobarla.
- **Recuperación:** el modelo de embeddings es en inglés y se usa sobre textos en español.
  Algunas preguntas puntuales (por ejemplo, el autor del libro) pueden no recuperar la página
  correcta.
- **Citas agrupadas:** un formato como `[p. 24, 25]` se cuenta como cita válida en el
  backend, pero la interfaz no lo resalta.
- **Demo pública:** la key de Groq es compartida, así que el uso de la demo consume su límite
  gratuito.
