"""
embedder.py
Convierte texto en vectores numéricos (embeddings) con un modelo local de
sentence-transformers. No usa APIs externas ni requiere key.
Los vectores salen normalizados, así que el producto interno entre dos de
ellos equivale a su similitud coseno (lo que usa FAISS en vector_store.py).
"""

from functools import lru_cache

import numpy as np
from sentence_transformers import SentenceTransformer

# Modelo liviano (~100 MB) que corre en CPU. Genera vectores de 384 dimensiones.
NOMBRE_MODELO = "all-MiniLM-L6-v2"
DIMENSION = 384


@lru_cache(maxsize=1)
def obtener_modelo():
    """
    Carga el modelo de embeddings y lo guarda en memoria.
    Gracias al cache, solo se carga la primera vez que se llama; las
    siguientes llamadas devuelven el mismo objeto sin volver a cargarlo.
    La primera vez en la máquina también lo descarga a la caché de HuggingFace.
    """
    return SentenceTransformer(NOMBRE_MODELO)


def vectorizar_textos(textos, batch_size=32):
    """
    Convierte una lista de textos en una matriz de vectores.

    Parámetros:
        textos: lista de strings.
        batch_size: cuántos textos procesa el modelo a la vez.

    Devuelve:
        Matriz numpy float32 de forma (cantidad_de_textos, 384), con cada
        vector normalizado (norma 1).
    """
    # Si no hay textos, se devuelve una matriz vacía con la forma correcta.
    if not textos:
        return np.empty((0, DIMENSION), dtype="float32")

    modelo = obtener_modelo()
    vectores = modelo.encode(
        textos,
        batch_size=batch_size,
        normalize_embeddings=True,   # norma 1: producto interno = coseno
        show_progress_bar=False,
        convert_to_numpy=True,
    )
    # FAISS trabaja con float32, así que se convierte acá una sola vez.
    return vectores.astype("float32")


def vectorizar_chunks(chunks):
    """
    Vectoriza los chunks que devuelve chunker.dividir_en_chunks().
    El orden de las filas coincide con el orden de la lista de chunks.
    """
    return vectorizar_textos([c["texto"] for c in chunks])


def vectorizar_consulta(consulta):
    """
    Vectoriza una pregunta del usuario.
    Devuelve un vector 1D de 384 números (float32, normalizado).
    """
    return vectorizar_textos([consulta])[0]
