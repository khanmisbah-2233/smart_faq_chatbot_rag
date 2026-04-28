# Smart FAQ Chatbot

An advanced FAQ chatbot that uses Retrieval-Augmented Generation (RAG) to answer questions from an uploaded knowledge base. The app extracts text, cleans it, chunks it, embeds it with a Hugging Face sentence-transformer model, stores vectors in FAISS, retrieves relevant context, and sends only that context to a Groq-hosted LLM.

## Features

- Upload PDF, TXT, Markdown, or DOCX knowledge-base files
- Extract, clean, and preprocess document text
- Split text into retrieval-friendly chunks
- Generate local embeddings with Hugging Face / Sentence Transformers
- Store and query embeddings with FAISS
- Retrieve relevant chunks before answer generation
- Generate grounded answers with Groq through LangChain
- Return a fallback response when no relevant context is found
- Secure API key handling with `.env`
- Streamlit interface for upload, indexing, retrieval controls, and chat

## Project Structure

```text
.
├── app.py
├── src/
│   ├── config.py
│   ├── document_loader.py
│   ├── llm_service.py
│   ├── rag_pipeline.py
│   ├── text_processing.py
│   └── vector_store.py
├── sample_data/
│   └── company_faq.txt
├── tests/
│   └── test_text_processing.py
├── .env.example
├── requirements.txt
└── README.md
```

## How It Works

1. Upload a PDF, TXT, Markdown, or DOCX file in the Streamlit sidebar.
2. The app extracts readable text from the uploaded file.
3. The extracted text is cleaned and split into meaningful chunks.
4. Each chunk is embedded using the configured Hugging Face embedding model.
5. Chunk embeddings are stored in a FAISS vector index.
6. When a user asks a question, the question is embedded and searched against FAISS.
7. The most relevant chunks are sent with the question to the Groq LLM.
8. The model answers using only the retrieved context.
9. If no chunk passes the relevance threshold, the app returns a fallback response.

## Setup

Create and activate a virtual environment:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
pip install -r requirements.txt
```

Create your local environment file:

```powershell
Copy-Item .env.example .env
```

Add your Groq API key to `.env`:

```env
GROQ_API_KEY=your_actual_groq_api_key
```

Run the app:

```powershell
streamlit run app.py
```

Then open the local Streamlit URL shown in the terminal.

## Configuration

The app reads these values from `.env`:

| Variable | Purpose | Default |
| --- | --- | --- |
| `GROQ_API_KEY` | Groq API key used by LangChain | Required |
| `GROQ_MODEL` | Groq chat model | `llama-3.3-70b-versatile` |
| `EMBEDDING_MODEL_NAME` | Sentence-transformer embedding model | `sentence-transformers/all-MiniLM-L6-v2` |
| `CHUNK_SIZE` | Character length of each chunk | `900` |
| `CHUNK_OVERLAP` | Character overlap between chunks | `150` |
| `TOP_K` | Number of chunks retrieved per question | `4` |
| `MIN_RELEVANCE_SCORE` | Fallback threshold for retrieved chunks | `0.35` |
| `LLM_TEMPERATURE` | Groq model temperature | `0.1` |

## Usage Tips

- Use `sample_data/company_faq.txt` for a quick test.
- The first embedding run may take longer because the sentence-transformer model can be downloaded locally.
- Raise `MIN_RELEVANCE_SCORE` if the chatbot answers too broadly.
- Lower `MIN_RELEVANCE_SCORE` if valid answers are falling back too often.
- Keep source files focused on the domain you want the chatbot to answer from.

## Fallback Behavior

The chatbot does not ask the Groq model to answer when FAISS does not return chunks above the relevance threshold. Instead, it responds:

> I could not find that information in the provided knowledge base.

This prevents the system from making up answers outside the uploaded data.

## Run Tests

```powershell
pytest
```

