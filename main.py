import sys
from pgvector import Vector
import psycopg
import google.genai
from google.genai import types
from pgvector.psycopg import register_vector

 
from dotenv import load_dotenv 
from os import path
import os
from pathlib import Path
from enum import Enum, StrEnum

load_dotenv()

BAS_DIR = Path(__file__).resolve().parent

EMBEDDING_MODEL = "gemini-embedding-001"
DIMENSION = 768
DATABASE_URL = os.environ.get("DATABASE_URL")

class EmbeddingTaskType(StrEnum):   
    RETRIEVAL_DOCUMENT = "RETRIEVAL_DOCUMENT"
    RETRIEVAL_QUERY = "RETRIEVAL_QUERY"
    SEMANTIC_SIMILARITY = "SEMANTIC_SIMILARITY"
    CLASSIFICATION = "CLASSIFICATION"
    CLUSTERING = "CLUSTERING"

def embed(texts: list[str], task_type: str):
    with google.genai.Client(api_key=os.environ['GEMINI_API_KEY']) as client:
        response = client.models.embed_content(
            model=EMBEDDING_MODEL,
            contents=texts,
            config=types.EmbedContentConfig(
                output_dimensionality=DIMENSION, 
                task_type=task_type
            )
        )

    return [embedding.values for embedding in response.embeddings]


def index_documents():
    paths  = (BAS_DIR / "data" / "docs").glob("*")
    doc_texts = [path.read_text() for path in paths]

    with psycopg.connect(DATABASE_URL) as conn:
        with conn.execute("CREATE EXTENSION IF NOT EXISTS vector"):
            conn.execute(
                f"CREATE TABLE IF NOT EXISTS chunks (id SERIAL PRIMARY KEY, doc_name TEXT, content TEXT, embedding vector({DIMENSION}) NOT NULL)",
            )

            register_vector(conn)

            vectors = embed(texts = doc_texts, task_type="RETRIEVAL_DOCUMENT")

            for text, vector in zip(doc_texts, vectors):
                conn.execute(
                    f"INSERT INTO chunks (content, embedding) VALUES (%s, %s)",
                    (text[:30], Vector(vector))
                )

def search(question: str, top_k: int = 5):
    with psycopg.connect(DATABASE_URL) as conn:
        register_vector(conn)

        question_vector = Vector(embed([question], task_type="RETRIEVAL_QUERY")[0])

        return conn.execute(f"""
            SELECT id, content, embedding <=> %s AS distance
            FROM chunks
            ORDER BY distance
            LIMIT %s
        """, (question_vector, top_k)).fetchall()

def main():
    if "index" in sys.argv:
        index_documents()
        print("Documents indexed successfully.")
        return

    while True:
        question = input("Введите вопрос ")
        for id, content, distance in search(question):
            print(f"ID: {id} | Distance: {distance:.4f}")
            print(content)
            print("----------------")
        


if __name__ == "__main__":
    main()