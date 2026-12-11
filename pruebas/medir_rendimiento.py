"""Mide tiempos y memoria del pipeline RAG (Bloque 4 - Paso 2).

Uso (desde la raiz del proyecto, con el .venv activo):
    python -m pruebas.medir_rendimiento [ruta_pdf]

Por defecto usa data/Facundo.pdf. Hace 3 llamadas reales a Groq.
Requiere psutil, instalado solo en el .venv (no esta en requirements.txt).
"""
import os
import sys
import time
from pathlib import Path

import psutil
from dotenv import load_dotenv

# Raiz del proyecto en sys.path, por si se ejecuta de otra forma
RAIZ = Path(__file__).resolve().parent.parent
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

PDF_POR_DEFECTO = RAIZ / "data" / "Facundo.pdf"

# Preguntas de prueba (neutras, sobre el libro de demo)
PREGUNTAS = [
    "Quien es el gaucho malo segun el libro?",
    "Que dice el libro sobre la pampa?",
    "Quien fue Facundo Quiroga?",
]

PROCESO = psutil.Process(os.getpid())


def rss_mb():
    """Memoria residente actual del proceso, en MB."""
    return PROCESO.memory_info().rss / (1024 ** 2)


def pico_mb():
    """Pico de memoria del proceso en MB (solo Windows); None si no hay dato."""
    pico = getattr(PROCESO.memory_info(), "peak_wset", None)
    return None if pico is None else pico / (1024 ** 2)


def medir(etiqueta, funcion, *args, **kwargs):
    """Ejecuta funcion, imprime tiempo y RSS, y devuelve (resultado, segundos)."""
    t0 = time.perf_counter()
    resultado = funcion(*args, **kwargs)
    dt = time.perf_counter() - t0
    print(f"{etiqueta:<42} {dt:8.2f} s   RSS {rss_mb():8.1f} MB")
    return resultado, dt


def main():
    # Ruta explicita para que funcione igual desde cualquier directorio
    load_dotenv(RAIZ / ".env")

    ruta_pdf = Path(sys.argv[1]) if len(sys.argv) > 1 else PDF_POR_DEFECTO
    if not ruta_pdf.exists():
        print(f"ERROR: no existe el PDF: {ruta_pdf}")
        return 1

    print(f"PDF: {ruta_pdf.name}")
    print(f"{'Etapa':<42} {'Tiempo':>10}   {'Memoria':>12}")
    print("-" * 72)
    print(f"{'Inicio (python + psutil)':<42} {'':>10}   RSS {rss_mb():8.1f} MB")

    # --- Etapa 1: imports de los modulos del proyecto (incluye torch) ---
    def importar():
        from rag.pdf_loader import cargar_pdf
        from rag.chunker import dividir_en_chunks
        from rag.embedder import (
            obtener_modelo, vectorizar_chunks, vectorizar_consulta)
        from rag.vector_store import IndiceVectorial
        from rag.rag_chain import responder, obtener_cliente, K_RESULTADOS
        return (cargar_pdf, dividir_en_chunks, obtener_modelo,
                vectorizar_chunks, vectorizar_consulta, IndiceVectorial,
                responder, obtener_cliente, K_RESULTADOS)

    modulos, _ = medir("Imports de rag/", importar)
    (cargar_pdf, dividir_en_chunks, obtener_modelo, vectorizar_chunks,
     vectorizar_consulta, IndiceVectorial, responder, obtener_cliente,
     k_resultados) = modulos

    # --- Etapas 2 a 6: procesamiento del PDF ---
    paginas, t_pdf = medir("Cargar PDF", cargar_pdf, str(ruta_pdf))
    chunks, t_chunks = medir("Dividir en chunks", dividir_en_chunks, paginas)
    _, t_modelo = medir("Cargar modelo de embeddings", obtener_modelo)
    vectores, t_vect = medir("Vectorizar chunks", vectorizar_chunks, chunks)
    indice, t_indice = medir("Armar indice FAISS", IndiceVectorial,
                             chunks, vectores)

    total_proc = t_pdf + t_chunks + t_modelo + t_vect + t_indice
    print("-" * 72)
    print(f"Paginas: {len(paginas)} | Chunks: {len(chunks)} | "
          f"Vectores: {tuple(vectores.shape)}")
    print(f"Total procesar el PDF (sin imports): {total_proc:.2f} s")

    # --- Etapa 7: preguntas reales a Groq ---
    print()
    print(f"Preguntas (k={k_resultados}):")
    try:
        cliente = obtener_cliente()
    except Exception as exc:  # nunca mostrar datos sensibles
        print(f"ERROR al crear el cliente: {type(exc).__name__}")
        return 1

    filas = []
    for pregunta in PREGUNTAS:
        try:
            # Consulta y busqueda por separado (para ver su costo real)
            t0 = time.perf_counter()
            vec = vectorizar_consulta(pregunta)
            t_cons = time.perf_counter() - t0

            t0 = time.perf_counter()
            indice.buscar(vec, k=k_resultados)
            t_busq = time.perf_counter() - t0

            # Tiempo total de responder (repite consulta+busqueda adentro)
            t0 = time.perf_counter()
            res = responder(pregunta, indice, cliente=cliente,
                            k=k_resultados)
            t_total = time.perf_counter() - t0
        except Exception as exc:
            estado = getattr(exc, "status_code", None)
            print(f"  ERROR en '{pregunta}': {type(exc).__name__} "
                  f"(status: {estado})")
            continue

        t_groq = max(t_total - t_cons - t_busq, 0.0)
        filas.append((t_cons, t_busq, t_groq, t_total))
        print(f"  - {pregunta}")
        print(f"      consulta {t_cons:6.3f} s | busqueda {t_busq:6.3f} s | "
              f"groq (aprox) {t_groq:6.2f} s | total {t_total:6.2f} s")
        print(f"      paginas citadas: {res.get('paginas_citadas')} | "
              f"largo respuesta: {len(res.get('respuesta', ''))} car.")

    # --- Resumen final ---
    print()
    print("Resumen")
    print("-" * 72)
    if filas:
        n = len(filas)
        prom = [sum(f[i] for f in filas) / n for i in range(4)]
        print(f"Promedio ({n} preguntas): consulta {prom[0]:.3f} s | "
              f"busqueda {prom[1]:.3f} s | groq {prom[2]:.2f} s | "
              f"total {prom[3]:.2f} s")
    else:
        print("Sin preguntas exitosas.")
    pico = pico_mb()
    print(f"Memoria final (RSS): {rss_mb():.1f} MB")
    print("Pico de memoria: " + (f"{pico:.1f} MB" if pico is not None
                                 else "no disponible"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
