from dotenv import load_dotenv
import os

load_dotenv()  # Loads .env only once

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL")
LLM_MODEL = os.getenv("LLM_MODEL")
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL")
HF_API_KEY = os.getenv("HF_API_KEY")