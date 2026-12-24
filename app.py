"""Streamlit user interface. The RAG logic is in rag.py.

Streamlit runs this file from top to bottom after every user action.
st.session_state keeps the index and the chat between those runs.
"""

import os

import openai
import streamlit as st
from dotenv import load_dotenv

import rag


def show_sources(sources):
    pages = sorted({source.metadata["page"] for source in sources})
    page_list = ", ".join(str(page) for page in pages)
    with st.expander(f"Source text sent to the model (pages: {page_list})"):
        for source in sources:
            st.markdown(f"**Page {source.metadata['page']}**")
            # st.text shows the PDF text as it is, without rendering Markdown.
            st.text(source.page_content)


def show_message(message):
    with st.chat_message(message["role"]):
        # Plain text, so a malicious PDF cannot make the answer load remote images.
        st.text(message["text"])
        if message["role"] == "assistant":
            show_sources(message["sources"])


st.set_page_config(page_title="PDF RAG Chatbot", page_icon="📄")
st.title("📄 PDF RAG Chatbot")
st.caption("Upload a PDF and ask questions. Answers come only from the document.")

# override=True: the .env file wins over an old key in the Windows environment.
load_dotenv(override=True)
if not os.getenv("OPENAI_API_KEY"):
    st.error(
        "No OpenAI API key found. Copy .env.example to .env, "
        "add your key as OPENAI_API_KEY, and reload this page."
    )
    st.stop()

uploaded_file = st.file_uploader("PDF file", type="pdf", max_upload_size=20)
if uploaded_file is None:
    st.info("Upload a PDF to start. You can try sample.pdf from this project.")
    st.stop()

# Build the index only when a new file arrives, not on every rerun.
if st.session_state.get("file_id") != uploaded_file.file_id:
    try:
        with st.spinner("Reading and indexing the PDF..."):
            pages = rag.extract_pages(uploaded_file)
            chunks = rag.split_pages(pages)
            index = rag.build_index(chunks, rag.create_embeddings())
    except rag.PdfError as error:
        st.error(str(error))
        st.stop()
    except openai.OpenAIError as error:
        st.error(rag.explain_openai_error(error))
        st.stop()
    st.session_state.file_id = uploaded_file.file_id
    st.session_state.index = index
    st.session_state.messages = []

st.success(f"{uploaded_file.name} is ready ({len(st.session_state.index.chunks)} chunks).")

for message in st.session_state.messages:
    show_message(message)

if question := st.chat_input("Ask a question about the document"):
    user_message = {"role": "user", "text": question}
    show_message(user_message)
    try:
        with st.spinner("Searching the document..."):
            sources = rag.retrieve(question, st.session_state.index)
            answer = rag.answer_question(question, sources, rag.create_chat_model())
    except openai.OpenAIError as error:
        st.error(rag.explain_openai_error(error))
        st.stop()
    answer_message = {"role": "assistant", "text": answer, "sources": sources}
    show_message(answer_message)
    st.session_state.messages += [user_message, answer_message]
