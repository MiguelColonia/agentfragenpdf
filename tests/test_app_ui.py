from contextlib import contextmanager
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import app


class SpinnerRecorder:
    def __init__(self):
        self.messages = []

    @contextmanager
    def __call__(self, text):
        self.messages.append(text)
        yield


@pytest.mark.ui
def test_main_renderiza_titulo_y_menu_principal():
    # Given
    app_test = AppTest.from_file("app.py")

    # When
    app_test.run()

    # Then
    assert app_test.title[0].value == "⚖️ RAG Rechtsassistent"
    assert app_test.sidebar.radio[0].options == [
        app.MENU_CHAT,
        app.MENU_REPORTE,
        app.MENU_UPLOAD,
    ]


@pytest.mark.ui
def test_render_upload_view_muestra_exito_y_spinner(monkeypatch):
    # Given
    spinner = SpinnerRecorder()
    monkeypatch.setattr(app, "procesar_archivo", lambda archivo: True)
    monkeypatch.setattr(app.st, "spinner", spinner)
    app_test = AppTest.from_string("import app\napp.render_upload_view()")
    app_test.run()

    # When
    app_test.file_uploader[0].set_value(("ley.xml", b"<root>ok</root>", "text/xml")).run()
    app_test.button[0].click().run()

    # Then
    assert spinner.messages == ["Verarbeite Dokument..."]
    assert app_test.success[0].value == "Dokument erfolgreich indexiert!"


@pytest.mark.ui
def test_render_upload_view_muestra_error_si_falla_procesamiento(monkeypatch):
    # Given
    monkeypatch.setattr(app, "procesar_archivo", lambda archivo: False)
    app_test = AppTest.from_string("import app\napp.render_upload_view()")
    app_test.run()

    # When
    app_test.file_uploader[0].set_value(("ley.xml", b"<root>ok</root>", "text/xml")).run()
    app_test.button[0].click().run()

    # Then
    assert app_test.error[0].value == "Fehler beim Verarbeiten."


@pytest.mark.ui
def test_render_chat_view_muestra_respuesta_y_spinners(monkeypatch):
    # Given
    spinner = SpinnerRecorder()
    monkeypatch.setattr(app, "recuperar_contexto", lambda pregunta, top_k: "Kontext BGB")
    monkeypatch.setattr(app, "construir_prompt_chat", lambda contexto, pregunta: f"{contexto}::{pregunta}")
    monkeypatch.setattr(app, "solicitar_respuesta_modelo", lambda prompt: "Antwort fertig")
    monkeypatch.setattr(app.st, "spinner", spinner)
    app_test = AppTest.from_string("import app\napp.render_chat_view()")
    app_test.run()

    # When
    app_test.text_input[0].set_value("Welche Frist gilt?").run()

    # Then
    assert spinner.messages == ["Suche in Dokumenten...", "Die KI denkt nach..."]
    assert [item.value for item in app_test.markdown][-2:] == ["### Antwort:", "Antwort fertig"]


@pytest.mark.ui
def test_render_chat_view_muestra_error_ante_timeout(monkeypatch):
    # Given
    monkeypatch.setattr(app, "recuperar_contexto", lambda pregunta, top_k: "Kontext BGB")
    monkeypatch.setattr(app, "construir_prompt_chat", lambda contexto, pregunta: f"{contexto}::{pregunta}")

    def fake_timeout(prompt):
        raise TimeoutError("llm timeout")

    monkeypatch.setattr(app, "solicitar_respuesta_modelo", fake_timeout)
    app_test = AppTest.from_string("import app\napp.render_chat_view()")
    app_test.run()

    # When
    app_test.text_input[0].set_value("Welche Frist gilt?").run()

    # Then
    assert app_test.error[0].value == "Antwort konnte nicht generiert werden."


@pytest.mark.ui
def test_render_report_view_advierte_si_falta_tema():
    # Given
    app_test = AppTest.from_string("import app\napp.render_report_view()")
    app_test.run()

    # When
    app_test.button[0].click().run()

    # Then
    assert app_test.warning[0].value == "Bitte Thema eingeben."


@pytest.mark.ui
def test_render_report_view_muestra_preview_y_prepara_descarga(monkeypatch, tmp_path):
    # Given
    spinner = SpinnerRecorder()
    descarga = {}
    pdf_path = tmp_path / "Bericht.pdf"
    pdf_path.write_bytes(b"%PDF-1.4 test")

    monkeypatch.setattr(app, "recuperar_contexto", lambda tema, top_k: "Kontext Bericht")
    monkeypatch.setattr(app, "construir_prompt_informe", lambda tema, contexto: f"{tema}::{contexto}")
    monkeypatch.setattr(app, "solicitar_respuesta_modelo", lambda prompt: "Bericht final")
    monkeypatch.setattr(app, "generar_pdf_informe", lambda texto: str(pdf_path))
    monkeypatch.setattr(app.st, "spinner", spinner)

    def fake_download_button(label, data, file_name):
        descarga["label"] = label
        descarga["file_name"] = file_name
        descarga["size"] = len(data.read())

    monkeypatch.setattr(app.st, "download_button", fake_download_button)
    app_test = AppTest.from_string("import app\napp.render_report_view()")
    app_test.run()

    # When
    app_test.text_area[0].set_value("Klagefrist").run()
    app_test.button[0].click().run()

    # Then
    assert spinner.messages == ["Erstelle Bericht..."]
    assert [item.value for item in app_test.markdown][-2:] == ["### Vorschau:", "Bericht final"]
    assert descarga == {
        "label": "📥 PDF Herunterladen",
        "file_name": "Bericht.pdf",
        "size": Path(pdf_path).stat().st_size,
    }