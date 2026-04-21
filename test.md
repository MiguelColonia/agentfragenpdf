# Reporte de Testing: RAG Rechtsassistent

## 1. Suite de Pruebas
```python
# tests/conftest.py
from io import BytesIO


class UploadedFileStub:
    def __init__(self, name, content):
        self.name = name
        self._buffer = BytesIO(content)

    def read(self):
        return self._buffer.read()


# tests/test_app_core.py
from pathlib import Path
from types import SimpleNamespace

import pytest

import app_core
from tests.conftest import UploadedFileStub


def test_procesar_archivo_xml_guarda_fragmentos(monkeypatch, tmp_path):
    # Given
    archivo = UploadedFileStub("norma.xml", b"<root><article>Contenido legal</article></root>")
    registro = {}

    def fake_from_documents(*, documents, embedding, persist_directory):
        registro["documents"] = documents
        registro["embedding"] = embedding
        registro["persist_directory"] = persist_directory

    monkeypatch.setattr(app_core, "OllamaEmbeddings", lambda model: {"model": model})
    monkeypatch.setattr(app_core.Chroma, "from_documents", fake_from_documents)

    # When
    resultado = app_core.procesar_archivo(archivo, persist_directory=str(tmp_path))

    # Then
    assert resultado is True
    assert registro["persist_directory"] == str(tmp_path)
    assert len(registro["documents"]) >= 1


def test_procesar_archivo_rechaza_extension_desconocida(tmp_path):
    # Given
    archivo = UploadedFileStub("notas.txt", b"texto plano")

    # When
    resultado = app_core.procesar_archivo(archivo, persist_directory=str(tmp_path))

    # Then
    assert resultado is False


def test_procesar_archivo_rechaza_objeto_invalido(tmp_path):
    # Given
    archivo = object()

    # When
    resultado = app_core.procesar_archivo(archivo, persist_directory=str(tmp_path))

    # Then
    assert resultado is False


def test_procesar_archivo_retorna_false_cuando_no_hay_texto(monkeypatch, tmp_path):
    # Given
    archivo = UploadedFileStub("vacio.xml", b"<root></root>")
    monkeypatch.setattr(app_core, "crear_fragmentos", lambda texto_puro, **_: [])

    # When
    resultado = app_core.procesar_archivo(archivo, persist_directory=str(tmp_path))

    # Then
    assert resultado is False


def test_procesar_archivo_retorna_false_si_falla_pdf(monkeypatch, tmp_path):
    # Given
    archivo = UploadedFileStub("fallo.pdf", b"%PDF-1.4")

    class FakeLoader:
        def __init__(self, _):
            pass

        def load(self):
            raise RuntimeError("pdf error")

    monkeypatch.setattr(app_core, "PyPDFLoader", FakeLoader)

    # When
    resultado = app_core.procesar_archivo(archivo, persist_directory=str(tmp_path))

    # Then
    assert resultado is False


def test_recuperar_contexto_concatena_resultados(monkeypatch):
    # Given
    documentos = [
        SimpleNamespace(page_content="Ley 1"),
        SimpleNamespace(page_content="Ley 2"),
    ]

    class FakeVectorStore:
        def similarity_search(self, consulta, k):
            assert consulta == "plazo procesal"
            assert k == 3
            return documentos

    monkeypatch.setattr(app_core, "obtener_vectorstore", lambda **_: FakeVectorStore())

    # When
    contexto = app_core.recuperar_contexto("plazo procesal", top_k=3)

    # Then
    assert contexto == "Ley 1\n\nLey 2"


def test_recuperar_contexto_devuelve_vacio_para_consulta_invalida():
    # Given
    consulta = "   "

    # When
    contexto = app_core.recuperar_contexto(consulta, top_k=3)

    # Then
    assert contexto == ""


def test_construir_prompt_chat_incluye_contexto_y_pregunta():
    # Given
    contexto = "Parrafo de referencia"
    pregunta = "Welche Frist gilt?"

    # When
    prompt = app_core.construir_prompt_chat(contexto, pregunta)

    # Then
    assert "Parrafo de referencia" in prompt
    assert "Welche Frist gilt?" in prompt


def test_solicitar_respuesta_modelo_retorna_campo_response(monkeypatch):
    # Given
    registro = {}

    def fake_generate(*, model, prompt):
        registro["model"] = model
        registro["prompt"] = prompt
        return {"response": "Antwort fertig"}

    monkeypatch.setattr(app_core.ollama, "generate", fake_generate)

    # When
    respuesta = app_core.solicitar_respuesta_modelo("Prompt de prueba")

    # Then
    assert respuesta == "Antwort fertig"
    assert registro["prompt"] == "Prompt de prueba"


def test_generar_pdf_informe_crea_archivo_en_disco(tmp_path):
    # Given
    destino = tmp_path / "informe.pdf"

    # When
    ruta = app_core.generar_pdf_informe("Informe con acento y euro EUR", str(destino))

    # Then
    assert ruta == str(destino)
    assert Path(ruta).exists()
    assert Path(ruta).stat().st_size > 0


# tests/test_app_ui.py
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
    app_test = AppTest.from_function(app.render_upload_view)
    app_test.run()

    # When
    app_test.file_uploader[0].set_value(("ley.xml", b"<root>ok</root>", "text/xml"))
    app_test.button[0].click().run()

    # Then
    assert spinner.messages == ["Verarbeite Dokument..."]
    assert app_test.success[0].value == "✅ Dokument erfolgreich indexiert!"


@pytest.mark.ui
def test_render_upload_view_muestra_error_si_falla_procesamiento(monkeypatch):
    # Given
    monkeypatch.setattr(app, "procesar_archivo", lambda archivo: False)
    app_test = AppTest.from_function(app.render_upload_view)
    app_test.run()

    # When
    app_test.file_uploader[0].set_value(("ley.xml", b"<root>ok</root>", "text/xml"))
    app_test.button[0].click().run()

    # Then
    assert app_test.error[0].value == "❌ Fehler beim Verarbeiten."


@pytest.mark.ui
def test_render_chat_view_muestra_respuesta_y_spinners(monkeypatch):
    # Given
    spinner = SpinnerRecorder()
    monkeypatch.setattr(app, "recuperar_contexto", lambda pregunta, top_k: "Kontext BGB")
    monkeypatch.setattr(app, "construir_prompt_chat", lambda contexto, pregunta: f"{contexto}::{pregunta}")
    monkeypatch.setattr(app, "solicitar_respuesta_modelo", lambda prompt: "Antwort fertig")
    monkeypatch.setattr(app.st, "spinner", spinner)
    app_test = AppTest.from_function(app.render_chat_view)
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
    app_test = AppTest.from_function(app.render_chat_view)
    app_test.run()

    # When
    app_test.text_input[0].set_value("Welche Frist gilt?").run()

    # Then
    assert app_test.error[0].value == "❌ Antwort konnte nicht generiert werden."


@pytest.mark.ui
def test_render_report_view_advierte_si_falta_tema():
    # Given
    app_test = AppTest.from_function(app.render_report_view)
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
    app_test = AppTest.from_function(app.render_report_view)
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
```

## 2. Resultados de Ejecucion
- Framework configurado: `pytest` con `pytest.ini` y descubrimiento apuntando a `tests`.
- Ejecucion verificada: `17` tests pasados, `0` fallidos.
- Cobertura funcional incluida: happy path, entradas invalidas, errores de dependencias externas, timeout del LLM y estados de UI para upload, chat y generacion de informe.

## 3. Recomendaciones QA y UX
- Accesibilidad: los campos tienen labels visibles, pero Streamlit limita el control fino sobre `aria-*`; conviene revisar navegacion por teclado y contraste con el tema final en navegador real.
- Prevencion de doble envio: los botones de indexacion y generacion no se deshabilitan durante operaciones asincronas; se recomienda controlar un flag en `st.session_state` y usar `disabled=True` mientras haya procesamiento en curso.
- Robustez: la UI ya muestra errores amigables si falla la base vectorial o el LLM, pero sigue siendo recomendable registrar la excepcion para diagnostico operacional.