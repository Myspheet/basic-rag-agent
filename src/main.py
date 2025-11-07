from fastapi import FastAPI
from dotenv import load_dotenv
from .api.agent import RAGAgent

load_dotenv()

app = FastAPI()

ragAgent = RAGAgent()

# For now manually load the pdf documents
# ragAgent.add_document("data-intensive.pdf")
# ragAgent.add_document("grok.pdf")


@app.get("/")
async def root(query: str):
    # ingest_documents('resume.pdf')
    
    answer = ragAgent.query(query)
    # print(answer)
    return {"message": answer}