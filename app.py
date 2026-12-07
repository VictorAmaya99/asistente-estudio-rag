"""Interfaz del asistente de estudio (PDF -> chat)."""
import streamlit as st

# Debe ser la primera llamada a Streamlit
st.set_page_config(page_title="Asistente de estudio", page_icon="📚")

# Barra lateral: carga del documento
with st.sidebar:
    st.header("Tu documento")
    archivo = st.file_uploader("Subí un PDF con texto seleccionable", type="pdf")
    st.caption("Las páginas citadas son la posición en el PDF, "
               "que puede diferir del número impreso.")

# Area principal: chat
st.title("Asistente de estudio")

if archivo is None:
    st.info("Subí un PDF en la barra lateral para empezar.")
else:
    st.success(f"Archivo cargado: {archivo.name}")

# El chat queda deshabilitado hasta que haya un archivo
pregunta = st.chat_input("Preguntá sobre tu documento", disabled=archivo is None)

if pregunta:
    with st.chat_message("user"):
        st.write(pregunta)
    with st.chat_message("assistant"):
        st.write("Todavía no puedo responder: falta conectar el backend.")
