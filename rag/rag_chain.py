"""
rag_chain.py
Une todo el backend: busca los fragmentos más relevantes del PDF para una
pregunta, se los pasa a un LLM de Groq como contexto y devuelve la respuesta
junto con las páginas que cita. Para cambiar de modelo basta con editar MODELO.
"""

import os
import re
from pathlib import Path

from dotenv import load_dotenv
from groq import Groq

from rag.embedder import vectorizar_consulta

# --- Configuración ---------------------------------------------------------
MODELO = "openai/gpt-oss-20b"   # verificado como activo en la cuenta (Paso 6)
K_RESULTADOS = 6                # cuántos chunks se pasan como contexto
TEMPERATURA = 0.2               # baja: respuestas más fieles al texto
# Los modelos gpt-oss gastan tokens "pensando" antes de responder y eso cuenta
# dentro de este límite, por eso es amplio.
MAX_TOKENS_RESPUESTA = 2048

# Raíz del proyecto (la carpeta que contiene a rag/). Se carga el .env con
# ruta explícita; si no existe (p. ej. en Streamlit Cloud) no pasa nada.
RAIZ = Path(__file__).resolve().parent.parent
load_dotenv(RAIZ / ".env")

# Instrucciones fijas para el modelo. Lo clave: responder solo con el contexto
# y citar la página de cada dato con el formato [p. N].
PROMPT_SISTEMA = (
    "Sos un asistente de estudio que responde preguntas sobre un documento PDF. "
    "Respondé usando ÚNICAMENTE la información del contexto que te paso; no uses "
    "conocimiento externo.\n"
    "Reglas:\n"
    "1. Cada dato o afirmación que tomes del contexto debe llevar su página "
    "entre corchetes con este formato exacto: [p. 3]. Si usás varias páginas, "
    "ponelas separadas: [p. 3] [p. 5].\n"
    "2. Citá solo páginas que aparezcan en el contexto.\n"
    "3. Si el contexto no contiene la respuesta, decí claramente que esa "
    "información no aparece en el documento, y no inventes nada.\n"
    "4. Respondé en el mismo idioma de la pregunta, de forma clara y concisa."
)


def obtener_cliente(api_key=None):
    """
    Crea el cliente de Groq.
    Usa la key recibida por parámetro (útil con st.secrets en Streamlit Cloud)
    o, si no hay, la variable de entorno GROQ_API_KEY (cargada desde .env).
    """
    clave = api_key or os.getenv("GROQ_API_KEY")
    if not clave:
        raise ValueError(
            "Falta la GROQ_API_KEY: definila en .env o pasala como parámetro."
        )
    return Groq(api_key=clave)


def construir_mensajes(pregunta, resultados):
    """
    Arma la lista de mensajes para el LLM: las instrucciones fijas y un
    mensaje de usuario con el contexto (cada chunk marcado con su página)
    seguido de la pregunta.
    """
    contexto = "\n\n".join(
        f"[Página {r['pagina']}]\n{r['texto']}" for r in resultados
    )
    mensaje_usuario = f"Contexto:\n{contexto}\n\nPregunta: {pregunta}"
    return [
        {"role": "system", "content": PROMPT_SISTEMA},
        {"role": "user", "content": mensaje_usuario},
    ]


def extraer_paginas_citadas(texto):
    """
    Busca en la respuesta las citas con formato [p. 3] (o [p. 3, 5]) y
    devuelve el conjunto de números de página citados.
    """
    paginas = set()
    for grupo in re.findall(r"\[\s*p\.\s*([\d,\s]+)\]", texto):
        paginas.update(int(n) for n in re.findall(r"\d+", grupo))
    return paginas


def responder(pregunta, indice, cliente=None, k=K_RESULTADOS):
    """
    Responde una pregunta usando el índice del PDF.

    Parámetros:
        pregunta: texto de la pregunta del usuario.
        indice: IndiceVectorial ya armado (rag.vector_store).
        cliente: cliente de Groq; si es None se crea con obtener_cliente().
        k: cuántos chunks recuperar como contexto.

    Devuelve un dict con:
        "respuesta": texto generado por el modelo.
        "paginas_citadas": páginas citadas que SÍ estaban en el contexto.
        "paginas_no_recuperadas": páginas citadas que NO estaban en el
            contexto (posible cita inventada; conviene no mostrarlas).
        "fuentes": chunks recuperados (texto, página, id, score).
    """
    pregunta = pregunta.strip()
    if not pregunta:
        raise ValueError("La pregunta está vacía.")

    # 1) Recuperación: pregunta -> vector -> chunks más parecidos.
    resultados = indice.buscar(vectorizar_consulta(pregunta), k=k)

    # 2) Generación: el LLM responde con ese contexto.
    cliente = cliente or obtener_cliente()
    respuesta_llm = cliente.chat.completions.create(
        model=MODELO,
        reasoning_effort="low",
        messages=construir_mensajes(pregunta, resultados),
        temperature=TEMPERATURA,
        max_completion_tokens=MAX_TOKENS_RESPUESTA,
    )
    eleccion = respuesta_llm.choices[0]
    texto = (eleccion.message.content or "").strip()
    if not texto:
        # Pasa, por ejemplo, si el razonamiento agotó el límite de tokens.
        raise RuntimeError(
            f"El modelo devolvió una respuesta vacía (finish_reason={eleccion.finish_reason})."
        )

    # 3) Control de citas: se separan las válidas de las que no estaban en
    #    el contexto recuperado.
    citadas = extraer_paginas_citadas(texto)
    recuperadas = {r["pagina"] for r in resultados}
    return {
        "respuesta": texto,
        "paginas_citadas": sorted(citadas & recuperadas),
        "paginas_no_recuperadas": sorted(citadas - recuperadas),
        "fuentes": resultados,
    }
