"""Interfaz del asistente de estudio (PDF -> chat)."""
import hashlib
import re

import streamlit as st

from rag.chunker import dividir_en_chunks
from rag.embedder import obtener_modelo, vectorizar_chunks
from rag.pdf_loader import cargar_pdf
from rag.rag_chain import responder
from rag.vector_store import IndiceVectorial

# Debe ser la primera llamada a Streamlit
st.set_page_config(page_title="Asistente de estudio", page_icon="📚")


@st.cache_resource(show_spinner=False)
def cargar_modelo():
    """Carga el modelo de embeddings una sola vez."""
    return obtener_modelo()


def preparar_indice(archivo):
    """Procesa el PDF y devuelve el indice con sus datos."""
    paginas = cargar_pdf(archivo)
    if not paginas:
        raise ValueError("El PDF no tiene texto seleccionable.")
    chunks = dividir_en_chunks(paginas)
    cargar_modelo()
    indice = IndiceVectorial(chunks, vectorizar_chunks(chunks))
    return {"indice": indice, "paginas": len(paginas), "chunks": len(chunks),
            "textos": dict(paginas)}


def resaltar_citas(respuesta, citadas, no_recuperadas):
    """Resalta las citas validas y quita las de paginas no recuperadas."""
    def cambiar(marca):
        pagina = int(marca.group(1))
        if pagina in citadas:
            return f":blue-background[p. {pagina}]"
        return "" if pagina in no_recuperadas else marca.group(0)

    return re.sub(r"\[\s*p\.\s*(\d+)\s*\]", cambiar, respuesta)


def mostrar_mensaje(mensaje):
    """Dibuja un mensaje del historial."""
    with st.chat_message(mensaje["rol"]):
        st.markdown(mensaje["texto"])
        if mensaje.get("paginas"):
            lista = ", ".join(str(p) for p in mensaje["paginas"])
            st.caption(f"Páginas citadas: {lista}")
            textos = st.session_state["documento"]["textos"]
            for pagina in mensaje["paginas"]:
                with st.expander(f"Ver texto de la página {pagina}"):
                    st.text(textos.get(pagina, "Sin texto disponible."))


# Barra lateral: carga del documento
with st.sidebar:
    st.header("Tu documento")
    archivo = st.file_uploader("Subí un PDF con texto seleccionable", type="pdf")
    st.caption("Las páginas citadas son la posición en el PDF, "
               "que puede diferir del número impreso.")

# Area principal: chat
st.title("Asistente de estudio")

if archivo is None:
    st.session_state.pop("documento", None)
    st.info("Subí un PDF en la barra lateral para empezar.")
else:
    # La huella del contenido detecta si cambio el archivo
    huella = hashlib.sha256(archivo.getvalue()).hexdigest()
    if st.session_state.get("documento", {}).get("huella") != huella:
        st.session_state.pop("documento", None)
        try:
            with st.spinner("Procesando el documento..."):
                datos = preparar_indice(archivo)
            st.session_state["documento"] = {"huella": huella, **datos}
        except ValueError as e:
            st.error(str(e))
        except Exception as e:
            st.error(f"No se pudo procesar el PDF ({type(e).__name__}).")

documento = st.session_state.get("documento")
if documento:
    st.success(f"{archivo.name} listo: {documento['paginas']} páginas con texto, "
               f"{documento['chunks']} fragmentos.")

# El chat queda deshabilitado hasta que el indice este listo
pregunta = st.chat_input("Preguntá sobre tu documento", disabled=documento is None)

if documento:
    # El historial vive dentro del documento: se borra al cambiarlo
    mensajes = documento.setdefault("mensajes", [])
    for mensaje in mensajes:
        mostrar_mensaje(mensaje)

    if pregunta:
        usuario = {"rol": "user", "texto": pregunta}
        mostrar_mensaje(usuario)
        try:
            with st.spinner("Buscando en el documento..."):
                r = responder(pregunta, documento["indice"])
        except ValueError as e:
            st.error(str(e))
        except Exception as e:
            # Solo el tipo, para no exponer datos sensibles
            st.error(f"No se pudo obtener la respuesta ({type(e).__name__}). "
                     "Probá de nuevo en unos segundos.")
        else:
            asistente = {
                "rol": "assistant",
                "texto": resaltar_citas(r["respuesta"], r["paginas_citadas"],
                                        r["paginas_no_recuperadas"]),
                "paginas": r["paginas_citadas"],
            }
            mostrar_mensaje(asistente)
            mensajes.extend([usuario, asistente])
