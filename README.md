# PDF RAG Chatbot

A small proof of concept: upload a PDF, ask questions, and get answers based only on that document. The source text and page numbers are shown under each answer.

![Demo: one question answered with its source text, and one that the document does not answer](docs/demo.gif)

*Recorded with a free local model (`gemma3:4b` through Ollama), and shortened to skip waiting time.*

## How it works

RAG means "retrieval-augmented generation": find the relevant text first, then let the model answer from it.

**Once per PDF**

1. `pypdf` extracts the text page by page.
2. The text is split into chunks of up to 500 characters, with up to 100 characters of overlap. Each chunk keeps its page number.
3. OpenAI turns each chunk into an embedding, a list of numbers that represents its meaning.
4. The embeddings are stored in an in-memory FAISS index.

**Once per question**

1. The question is turned into an embedding too.
2. FAISS finds the 4 chunks closest in meaning to the question.
3. The chat model receives those chunks and the question. It is told to answer only from the chunks, or to say that the answer is not in the document.
4. The app shows the answer with the chunks and their page numbers.

| File | Purpose |
| --- | --- |
| `rag.py` | All RAG logic, with no UI code |
| `app.py` | Streamlit page |
| `tests/test_rag.py` | Tests with fake models, so they need no API key |
| `sample.pdf` | Manual for a fictional product, for trying the app |

LangChain provides the text splitter, the document type and the OpenAI wrappers. FAISS is called directly, because LangChain's FAISS wrapper is in `langchain-community`, which is [no longer maintained](https://github.com/langchain-ai/langchain-community/issues/674).

## Setup on Windows

You need Python 3.12 and either an [OpenAI API key](https://platform.openai.com/api-keys) with credit or [Ollama](#run-it-free-with-ollama). In PowerShell, from the project folder:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
Copy-Item .env.example .env
notepad .env
```

Put your key after `OPENAI_API_KEY=` and save. The chat and embedding models can be changed in the same file.

### Run it free with Ollama

[Ollama](https://ollama.com) runs models on your own computer and offers the same kind of API as OpenAI, so the code does not change. Install it and download two models (about 3.7 GB):

```powershell
ollama pull gemma3:4b
ollama pull nomic-embed-text
```

Then use these values in `.env`:

```
OPENAI_API_KEY=ollama
OPENAI_BASE_URL=http://localhost:11434/v1
CHAT_MODEL=gemma3:4b
EMBEDDING_MODEL=nomic-embed-text
```

The key is not checked, but it cannot be empty. The first question is slow while the model loads.

## Run

```powershell
.venv\Scripts\python -m streamlit run app.py
```

The page opens at http://localhost:8501. Upload `sample.pdf` and try:

- How long does a full tank last in Eco mode?
- What does a blinking red light mean?
- Does it work with solar power? (not in the document)

Run the tests:

```powershell
.venv\Scripts\python -m pytest
```

## Limitations

- No OCR. Scanned PDFs without a text layer are rejected.
- Tables, columns and images are not handled well, because only plain text is extracted.
- Chunks never cross a page break, so a sentence that continues on the next page is split.
- Each question is independent. The bot does not remember earlier questions, so "and how much does it cost?" will not work as a follow-up.
- Only 4 chunks are used per question. Questions about the whole document, such as "summarize this", get incomplete answers.
- The model can still make mistakes. Check the source text under the answer.
- PDF text is sent as data, separate from the instructions. This lowers the risk of prompt injection but does not remove it.
- With OpenAI, the PDF text and questions are sent to its servers, so do not upload confidential documents. With Ollama on your own computer, they stay there.
- Small local models are less reliable than larger ones. For example, `gemma3:4b` sometimes gives a correct answer and then adds that it could not find one.
- One PDF at a time. The index is lost when the page is reloaded.
