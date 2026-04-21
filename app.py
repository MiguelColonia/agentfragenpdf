import streamlit as st

from app_core import (
    construir_prompt_chat,
    construir_prompt_informe,
    generar_pdf_informe,
    procesar_archivo,
    recuperar_contexto,
    solicitar_respuesta_modelo,
)


MENU_CHAT = "💬 Chat mit Dokumenten"
MENU_REPORTE = "📄 PDF-Bericht erstellen"
MENU_UPLOAD = "📂 Gesetze hochladen"


def render_upload_view():
    st.header("Dokumente hochladen")
    st.write("Laden Sie hier Ihre PDF- oder XML-Dateien hoch.")

    archivo = st.file_uploader("Datei auswählen (PDF/XML)", type=["pdf", "xml"])

    if archivo and st.button("Dokument indexieren"):
        with st.spinner("Verarbeite Dokument..."):
            exito = procesar_archivo(archivo)

        if exito:
            st.success("✅ Dokument erfolgreich indexiert!")
        else:
            st.error("❌ Fehler beim Verarbeiten.")


def render_chat_view():
    st.header("Stellen Sie eine rechtliche Frage")
    pregunta_usuario = st.text_input("Ihre Frage:")

    if pregunta_usuario:
        try:
            with st.spinner("Suche in Dokumenten..."):
                contexto_legal = recuperar_contexto(pregunta_usuario, top_k=3)

            prompt_sistema = construir_prompt_chat(contexto_legal, pregunta_usuario)

            with st.spinner("Die KI denkt nach..."):
                respuesta_texto = solicitar_respuesta_modelo(prompt_sistema)

            st.markdown("### Antwort:")
            st.write(respuesta_texto)
        except Exception:
            st.error("❌ Antwort konnte nicht generiert werden.")


def render_report_view():
    st.header("Generieren Sie einen formellen Bericht")
    tema_informe = st.text_area("Thema des Berichts:")

    if st.button("Bericht generieren"):
        if not tema_informe:
            st.warning("Bitte Thema eingeben.")
            return

        try:
            with st.spinner("Erstelle Bericht..."):
                contexto = recuperar_contexto(tema_informe, top_k=5)
                prompt = construir_prompt_informe(tema_informe, contexto)
                texto_informe = solicitar_respuesta_modelo(prompt)
                ruta_pdf = generar_pdf_informe(texto_informe)

            st.markdown("### Vorschau:")
            st.write(texto_informe)

            with open(ruta_pdf, "rb") as file_handle:
                st.download_button(
                    "📥 PDF Herunterladen",
                    file_handle,
                    file_name="Bericht.pdf",
                )
        except Exception:
            st.error("❌ Bericht konnte nicht erstellt werden.")


def main():
    st.set_page_config(page_title="RAG Rechtsassistent", page_icon="⚖️")
    st.title("⚖️ RAG Rechtsassistent")

    menu = st.sidebar.radio(
        "Menü auswählen:",
        [MENU_CHAT, MENU_REPORTE, MENU_UPLOAD],
    )

    if menu == MENU_UPLOAD:
        render_upload_view()
    elif menu == MENU_CHAT:
        render_chat_view()
    elif menu == MENU_REPORTE:
        render_report_view()


if __name__ == "__main__":
    main()