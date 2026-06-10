import chromadb
from sentence_transformers import SentenceTransformer
import google.generativeai as genai

# Gemini API
genai.configure(api_key="YOUR-API-KEY")

model = genai.GenerativeModel("gemini-2.5-flash")

# ChromaDB
client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_collection("airflow_docs")

# Embedding Model
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

while True:

    question = input("\nAsk a question: ")

    if question.lower() == "exit":
        break

    query_embedding = embedding_model.encode(question).tolist()

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=3
    )

    context = "\n\n".join(results["documents"][0])

    prompt = f"""
You are an Apache Airflow expert.

Use the context below to answer the question.

Context:
{context}

Question:
{question}
"""

    response = model.generate_content(prompt)

    print("\nAnswer:\n")
    print(response.text)