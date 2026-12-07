"""
Modulo pdf_loader: lectura de un PDF pagina por pagina.

Es el primer paso del pipeline RAG. Devuelve el texto de cada pagina junto con
su numero, que despues se conserva como metadato en cada chunk para poder citar
la pagina fuente en las respuestas.
"""

from pypdf import PdfReader


def cargar_pdf(origen):
    """
    Lee un PDF y devuelve el texto de cada pagina que tenga contenido.

    Parametros:
        origen: ruta al archivo (str o Path) o un archivo abierto/subido
                (por ejemplo, el UploadedFile de Streamlit).

    Devuelve:
        Lista de tuplas (nro_pagina, texto). El numero de pagina es la posicion
        fisica en el PDF y empieza en 1. Las paginas sin texto (por ejemplo,
        escaneadas como imagen) se omiten, asi que la lista puede venir vacia.
    """
    # PdfReader acepta tanto una ruta como un objeto tipo archivo.
    lector = PdfReader(origen)

    paginas = []
    # enumerate con start=1 para que el numero coincida con la pagina fisica.
    for nro_pagina, pagina in enumerate(lector.pages, start=1):
        # extract_text() puede devolver None o cadena vacia en paginas sin texto.
        texto = (pagina.extract_text() or "").strip()
        if texto:
            paginas.append((nro_pagina, texto))

    return paginas
