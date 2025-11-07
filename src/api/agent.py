import chromadb
import os

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
from openai import OpenAI

from pathlib import Path
from src.config import OPENAI_BASE_URL, LLM_MODEL, EMBEDDING_MODEL, HF_API_KEY

class RAGAgent:
    def __init__(self):
        self.client = OpenAI(
            base_url=OPENAI_BASE_URL, api_key=HF_API_KEY
        )
        chroma = chromadb.PersistentClient(path="./vector_db")
        self.collection = chroma.get_or_create_collection("documents")
        self.embedding_model = SentenceTransformer(
            EMBEDDING_MODEL
        )
        self.doc_ids = []

    def add_document(self, file_path: str):
        doc_id = Path(file_path).stem
        self.doc_ids.append(doc_id)

        documents = self.load_documents(file_path)

        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=0)
        chunks = text_splitter.split_documents(documents)
        for i, chunk in enumerate(chunks):
            embedding = self.embedding_model.encode(chunk.page_content)

            self.collection.add(
                documents=[chunk.page_content],
                embeddings=[embedding],
                metadatas=[{"source": file_path, "doc_id": doc_id, "chunk_index": i}],
                ids=[f"${doc_id}_{i}"],
            )

    def load_documents(self, path):
        if path.endswith(".pdf"):
            loader = PyPDFLoader(path)
        else:
            loader = TextLoader(path)
        documents = loader.load()

        return documents

    def list_documents(self):
        documents = self.collection.list()
        print(documents)
        sources = set(meta["sources"] for meta in documents["metadatas"])
        return list(sources)

    def query(self, question: str, top_k=5):
        """Query across all documents"""
        query_embedding = self.embedding_model.encode(question).tolist()

        results = self.collection.query(
            query_embeddings=[query_embedding], n_results=top_k
        )

        context_with_sources = [
            {
                "content": doc,
                "source": meta["source"],
                "chunk_index": meta["chunk_index"],
            }
            for doc, meta in zip(results["documents"][0], results["metadatas"][0])
        ]

        context = "\n\n".join(
            [
                f"[Source: {item['source']}]\n{item['content']}"
                for item in context_with_sources
            ]
        )

        completion = self.client.chat.completions.create(
            model=LLM_MODEL,  # or "gpt-4.1"
            messages=[
                {
                    "role": "system",
                    "content": "You are a helpful AI agent that answers using the provided context.",
                },
                {
                    "role": "user",
                    "content": f"Context:\n{context}\n\nQuestion: {question}",
                },
            ],
        )

        return completion.choices[0].message.content
