"""
vector_store.py
Índice vectorial con FAISS: guarda los vectores de los chunks y permite
buscar los más parecidos a una pregunta. Cada resultado trae el texto y la
página del chunk, que es lo que luego se cita en la respuesta.
"""

import faiss
import numpy as np


class IndiceVectorial:
    """
    Combina un índice FAISS con la lista de chunks original.
    FAISS solo devuelve posiciones (0, 1, 2...), así que esta clase guarda
    los chunks en el mismo orden para poder traducir posición -> chunk.
    """

    def __init__(self, chunks, vectores):
        """
        Parámetros:
            chunks: lista de dicts de chunker.dividir_en_chunks().
            vectores: matriz (cantidad_de_chunks, dimensión) de embedder,
                      con las filas en el mismo orden que los chunks.
        """
        if len(chunks) == 0:
            raise ValueError("No hay chunks para indexar.")
        if len(chunks) != len(vectores):
            raise ValueError(
                f"Cantidad distinta de chunks ({len(chunks)}) y vectores ({len(vectores)})."
            )

        self.chunks = chunks
        # IndexFlatIP = búsqueda exacta por producto interno. Con vectores
        # normalizados, el producto interno es igual a la similitud coseno.
        self.indice = faiss.IndexFlatIP(vectores.shape[1])
        # FAISS exige float32 y memoria contigua.
        self.indice.add(np.ascontiguousarray(vectores, dtype="float32"))

    def buscar(self, vector_consulta, k=4):
        """
        Busca los k chunks más parecidos a la consulta.

        Parámetros:
            vector_consulta: vector 1D de embedder.vectorizar_consulta().
            k: cuántos resultados devolver como máximo.

        Devuelve:
            Lista de dicts (copias de los chunks) con las claves "texto",
            "pagina", "id" y "score" (similitud coseno, más alto = más
            parecido), ordenada de mayor a menor score.
        """
        # No se pueden pedir más resultados que chunks indexados.
        k = min(k, len(self.chunks))
        consulta = np.ascontiguousarray(vector_consulta, dtype="float32").reshape(1, -1)
        puntajes, posiciones = self.indice.search(consulta, k)

        resultados = []
        for puntaje, posicion in zip(puntajes[0], posiciones[0]):
            # FAISS usa -1 cuando no encuentra suficientes resultados.
            if posicion == -1:
                continue
            resultado = dict(self.chunks[posicion])  # copia: no toca el chunk original
            resultado["score"] = float(puntaje)
            resultados.append(resultado)
        return resultados
