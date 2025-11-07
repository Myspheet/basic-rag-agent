# 📄 RAG-Powered Document Q&A System (FastAPI + Python)

A **Retrieval-Augmented Generation (RAG)** microservice that allows you
to:

-   Upload one or multiple PDF / text documents
-   Automatically chunk + embed them using `SentenceTransformer`
-   Store vector embeddings in **ChromaDB** for fast semantic search
-   Ask questions and receive context-aware answers from an LLM

> ✅ Chat with your documents --- the model answers based only on
> retrieved document context.

------------------------------------------------------------------------

## 🚀 Features

  -----------------------------------------------------------------------
  Feature                       Description
  ----------------------------- -----------------------------------------
  📁 Multi-document support     Add any number of PDFs or text files.

  🔎 Embeddings-based search    Uses `SentenceTransformer` to compute
                                embeddings.

  💾 Persistent vector DB       Stores vectors in ChromaDB
                                (`./vector_db/`).

  🤖 RAG pipeline               Retrieval → Context building → LLM
                                answer.

  ⚡ FastAPI endpoint           Query your knowledge base via HTTP.

  🔌 OpenAI-compatible API      Works with Hugging Face or OpenAI.
  -----------------------------------------------------------------------

------------------------------------------------------------------------

## 🛠️ Tech Stack

  -----------------------------------------------------------------------
  Component                               Library
  --------------------------------------- -------------------------------
  Web server                              FastAPI

  Vector database                         ChromaDB

  Embeddings                              SentenceTransformer
                                          (`all-MiniLM-L6-v2` or any HF
                                          embedding model)

  LLM (generation)                        Hugging Face or OpenAI
                                          (OpenAI-compatible API)

  PDF/Text loaders                        Langchain (for document
                                          ingestion and text chunking)
  -----------------------------------------------------------------------

------------------------------------------------------------------------

## 📂 Project Structure

    .
    ├── api/
    │   └── agent.py          # RAGAgent class handling embedding, retrieval, LLM generation
    ├── main.py               # FastAPI app entry point
    ├── vector_db/            # Persistent ChromaDB storage
    ├── requirements.txt
    ├── .env                  # Model configuration + API keys
    └── README.md

------------------------------------------------------------------------

## ⚙️ Setup & Installation

### 1️⃣ Install dependencies

``` sh
pip install -r requirements.txt
```

### 2️⃣ Create `.env`

Create a file named `.env` in the root folder:

    EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
    LLM_MODEL=meta-llama/Llama-3-70b-instruct
    OPENAI_BASE_URL=https://api.endpoints.huggingface.cloud/v1
    HF_API_KEY=your_huggingface_api_key_here

> 🔐 Works with Hugging Face or any OpenAI-compatible endpoint.

------------------------------------------------------------------------

## ▶️ Running the API

Start the server:

``` sh
uvicorn main:app --reload
```

API docs available at:

👉 http://localhost:8000/docs\
👉 http://localhost:8000/redoc

------------------------------------------------------------------------

## 🧪 Usage

### (Optional) Ingest documents

In `main.py`:

``` python
ragAgent.add_document("data-intensive.pdf")
ragAgent.add_document("grok.pdf")
```

### Query the agent

    GET /?query=What is the difference between batch and stream processing?

Response:

``` json
{
  "message": "Batch processing ..."
}
```

------------------------------------------------------------------------

## 🔍 How It Works (RAG Flow)

``` mermaid
flowchart LR
    A[PDF/Text Document] --> B[Chunk Text]
    B --> C[Generate Embeddings]
    C --> D[Store in ChromaDB]
    E[User Question] --> F[Embedding Search]
    F --> G[Retrieve Top-K Chunks]
    G --> H[LLM generates answer using retrieved context]
```

------------------------------------------------------------------------

## ✅ Future Enhancements

-   File upload endpoint (multipart)
-   Authentication per user (user-level metadata filtering)
-   Frontend UI (Next.js or React)
-   Docker container build

------------------------------------------------------------------------
