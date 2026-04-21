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