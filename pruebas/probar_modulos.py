"""Prueba de los modulos de rag/ sin Streamlit.

Uso: python -m pruebas.probar_modulos [ruta_pdf]
"""
import sys
import time

from pypdf import PdfReader

from rag.chunker import dividir_en_chunks
from rag.embedder import vectorizar_chunks, vectorizar_consulta
from rag.pdf_loader import cargar_pdf
from rag.rag_chain import K_RESULTADOS, MODELO, responder
from rag.vector_store import IndiceVectorial

# La ultima pregunta es ajena al libro: no deberia inventar
PREGUNTAS = [
    "Quien fue Facundo Quiroga?",
    "Que es un rastreador y que habilidades tiene?",
    "Cual es la capital de Japon?",
]
fallas = []


def verificar(condicion, nombre):
    """Muestra el resultado de un control y registra las fallas."""
    print(("  [OK] " if condicion else "  [FALLA] ") + nombre)
    if not condicion:
        fallas.append(nombre)


def main():
    """Recorre el flujo completo, controlando cada modulo."""
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ruta = sys.argv[1] if len(sys.argv) > 1 else "data/Facundo.pdf"

    print("1) pdf_loader:", ruta)
    total = len(PdfReader(ruta).pages)
    paginas = cargar_pdf(ruta)
    print("  paginas totales:", total, "| con texto:", len(paginas))
    verificar(len(paginas) > 0, "hay texto extraible")
    if not paginas:
        return
    # Muestras para revisar a ojo que la obra este completa
    for numero, texto in (paginas[0], paginas[-1]):
        print("  muestra p.", numero, ":", " ".join(texto.split())[:200])

    print("2) chunker")
    chunks = dividir_en_chunks(paginas)
    mayor = max(len(c["texto"]) for c in chunks)
    validas = {numero for numero, _ in paginas}
    print("  chunks:", len(chunks), "| mayor:", mayor)
    verificar(mayor <= 800, "ningun chunk supera 800 caracteres")
    verificar(all(c["pagina"] in validas for c in chunks), "paginas validas")
    verificar([c["id"] for c in chunks] == list(range(len(chunks))), "ids correlativos")

    print("3) embedder")
    inicio = time.perf_counter()
    vectores = vectorizar_chunks(chunks)
    print("  forma:", vectores.shape, "| segundos (incluye carga):",
          round(time.perf_counter() - inicio, 1))
    verificar(vectores.shape == (len(chunks), 384), "forma (N, 384)")
    verificar(str(vectores.dtype) == "float32", "tipo float32")
    normas = (vectores ** 2).sum(axis=1) ** 0.5
    verificar(bool((abs(normas - 1) < 1e-3).all()), "vectores de norma 1")

    print("4) vector_store")
    indice = IndiceVectorial(chunks, vectores)
    mejor = indice.buscar(vectores[0], k=1)[0]
    verificar(mejor["score"] > 0.999, "un chunk se encuentra a si mismo")

    print("5) rag_chain | modelo:", MODELO)
    for pregunta in PREGUNTAS:
        print("\nPREGUNTA:", pregunta)
        hallados = indice.buscar(vectorizar_consulta(pregunta), k=K_RESULTADOS)
        print("  recuperadas (pag, score):",
              [(h["pagina"], round(float(h["score"]), 3)) for h in hallados])
        try:
            r = responder(pregunta, indice)
        except Exception as e:
            # Solo tipo y status, para no exponer datos sensibles
            print("  error:", type(e).__name__, getattr(e, "status_code", ""))
            fallas.append("llamada a Groq")
            continue
        print("  respuesta:", r["respuesta"])
        print("  citadas:", r["paginas_citadas"],
              "| no recuperadas:", r["paginas_no_recuperadas"])


if __name__ == "__main__":
    main()
    print("\nFALLAS:", fallas if fallas else "ninguna en los controles automaticos")
    sys.exit(1 if fallas else 0)
