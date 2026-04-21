import os
import tempfile
from xml.etree import ElementTree

import ollama
from fpdf import FPDF
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter


MODELO_EMBEDDING = "nomic-embed-text"
MODELO_LLM = "qwen2.5:7b-instruct-q4_K_M"
DIRECTORIO_DB = "./db_leyes"


def asegurar_directorio_db(persist_directory=DIRECTORIO_DB):
    os.makedirs(persist_directory, exist_ok=True)
    return persist_directory


asegurar_directorio_db()


def obtener_extension_archivo(nombre_archivo):
    if not nombre_archivo or "." not in nombre_archivo:
        return ""
    return nombre_archivo.rsplit(".", 1)[-1].lower()


def extraer_texto_pdf(archivo_subido):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp_file:
        temp_file.write(archivo_subido.read())
        temp_path = temp_file.name

    try:
        loader = PyPDFLoader(temp_path)
        paginas = loader.load()
        return "\n".join(pagina.page_content for pagina in paginas)
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)


def extraer_texto_xml(archivo_subido):
    contenido_xml = archivo_subido.read()
    if isinstance(contenido_xml, bytes):
        contenido_xml = contenido_xml.decode("utf-8")

    raiz = ElementTree.fromstring(contenido_xml)
    fragmentos = [texto.strip() for texto in raiz.itertext() if texto and texto.strip()]
    return "\n".join(fragmentos)


def crear_fragmentos(texto_puro, *, chunk_size=1000, chunk_overlap=200):
    if not isinstance(texto_puro, str) or not texto_puro.strip():
        return []

    separador = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    return separador.create_documents([texto_puro])


def guardar_fragmentos(
    fragmentos,
    *,
    persist_directory=DIRECTORIO_DB,
    embedding_model=MODELO_EMBEDDING,
):
    asegurar_directorio_db(persist_directory)
    Chroma.from_documents(
        documents=fragmentos,
        embedding=OllamaEmbeddings(model=embedding_model),
        persist_directory=persist_directory,
    )


def procesar_archivo(archivo_subido, *, persist_directory=DIRECTORIO_DB):
    if archivo_subido is None:
        return False

    if not hasattr(archivo_subido, "name") or not hasattr(archivo_subido, "read"):
        return False

    extension = obtener_extension_archivo(archivo_subido.name)

    try:
        if extension == "pdf":
            texto_puro = extraer_texto_pdf(archivo_subido)
        elif extension == "xml":
            texto_puro = extraer_texto_xml(archivo_subido)
        else:
            return False

        fragmentos = crear_fragmentos(texto_puro)
        if not fragmentos:
            return False

        guardar_fragmentos(fragmentos, persist_directory=persist_directory)
    except Exception:
        return False

    return True


def obtener_vectorstore(
    *,
    persist_directory=DIRECTORIO_DB,
    embedding_model=MODELO_EMBEDDING,
):
    asegurar_directorio_db(persist_directory)
    return Chroma(
        persist_directory=persist_directory,
        embedding_function=OllamaEmbeddings(model=embedding_model),
    )


def recuperar_contexto(consulta, *, top_k, persist_directory=DIRECTORIO_DB):
    if not isinstance(consulta, str) or not consulta.strip():
        return ""

    db = obtener_vectorstore(persist_directory=persist_directory)
    documentos_recuperados = db.similarity_search(consulta, k=top_k)
    return "\n\n".join(doc.page_content for doc in documentos_recuperados)


_SYSTEM_CHAT = """\
Du bist ein erfahrener deutscher Rechtsassistent mit Fachkenntnissen im deutschen und österreichischen Recht. \
Deine Aufgabe ist es, präzise und verständliche Antworten auf rechtliche Fragen zu geben.

Regeln:
- Antworte AUSSCHLIESSLICH auf Deutsch.
- Stütze deine Antwort NUR auf den bereitgestellten Gesetzeskontext. Erfinde keine Paragraphen oder Urteile.
- Zitiere relevante Paragraphen oder Artikel direkt aus dem Kontext (z. B. „Gemäß § 242 BGB …").
- Wenn der Kontext keine ausreichende Grundlage bietet, schreibe: „Dazu liegen mir keine ausreichenden Informationen aus den hinterlegten Dokumenten vor."
- Gliedere deine Antwort klar: erst die rechtliche Grundlage, dann die Erläuterung, ggf. praktische Hinweise.
- Verwende keine Umgangssprache. Schreibe sachlich und professionell.\
"""

_SYSTEM_INFORME = """\
Du bist ein erfahrener Rechtsanwalt und erstellst formelle juristische Gutachten und Berichte auf Deutsch.

Regeln:
- Antworte AUSSCHLIESSLICH auf Deutsch.
- Stütze den Bericht NUR auf den bereitgestellten Gesetzeskontext.
- Struktur des Berichts:
  1. Titel und Datum
  2. Sachverhalt / Fragestellung
  3. Rechtliche Grundlagen (mit Zitaten aus dem Kontext)
  4. Rechtliche Würdigung
  5. Ergebnis und Empfehlung
- Zitiere Paragraphen präzise. Erfinde keine Gesetzestexte.
- Schreibe formal, sachlich und juristisch korrekt.\
"""


def construir_prompt_chat(contexto_legal, pregunta_usuario):
    return (
        f"{_SYSTEM_CHAT}\n\n"
        f"--- GESETZLICHER KONTEXT ---\n{contexto_legal}\n\n"
        f"--- FRAGE ---\n{pregunta_usuario}\n\n"
        f"--- ANTWORT ---"
    )


def construir_prompt_informe(tema_informe, contexto):
    return (
        f"{_SYSTEM_INFORME}\n\n"
        f"--- GESETZLICHER KONTEXT ---\n{contexto}\n\n"
        f"--- THEMA DES BERICHTS ---\n{tema_informe}\n\n"
        f"--- BERICHT ---"
    )


def solicitar_respuesta_modelo(prompt, *, model=MODELO_LLM):
    respuesta = ollama.generate(model=model, prompt=prompt)
    return respuesta["response"]


def generar_pdf_informe(contenido_texto, nombre_archivo="Rechtsbericht.pdf"):
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", size=12)

    texto_limpio = contenido_texto.encode("latin-1", "replace").decode("latin-1")

    pdf.multi_cell(0, 10, text=texto_limpio)
    pdf.output(nombre_archivo)
    return nombre_archivo