"""
chunker.py
Divide el texto de cada página del PDF en fragmentos (chunks) más chicos,
conservando el número de página de origen en cada uno. Ese número es lo que
permite que el asistente cite la página fuente al responder.
"""

from langchain_text_splitters import RecursiveCharacterTextSplitter


def dividir_en_chunks(paginas, chunk_size=800, chunk_overlap=100):
    """
    Divide las páginas en chunks, página por página.

    Parámetros:
        paginas: lista de tuplas (nro_pagina, texto), como la que devuelve
                 pdf_loader.cargar_pdf().
        chunk_size: tamaño máximo de cada chunk, en caracteres.
        chunk_overlap: caracteres que se repiten entre chunks consecutivos
                       de una MISMA página, para no cortar ideas por la mitad.

    Devuelve:
        Lista de diccionarios con las claves:
            "texto":  contenido del chunk.
            "pagina": número de página físico del PDF (empieza en 1).
            "id":     número correlativo del chunk en todo el documento
                      (empieza en 0).
    """
    # El splitter prueba cortar por párrafos, luego por líneas, luego por
    # espacios, y recién al final por caracteres sueltos.
    divisor = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    chunks = []
    for nro_pagina, texto in paginas:
        # Se divide cada página por separado: así ningún chunk mezcla
        # páginas y el número de página asociado siempre es exacto.
        for fragmento in divisor.split_text(texto):
            chunks.append({
                "texto": fragmento,
                "pagina": nro_pagina,
                "id": len(chunks),
            })
    return chunks
