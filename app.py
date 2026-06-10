import streamlit as st
import chromadb
import google.generativeai as genai
from sentence_transformers import SentenceTransformer
import os

# ==========================
# Page Config
# ==========================

st.set_page_config(
    page_title="AI-Powered Airflow Assistant",
    page_icon="🚀"
)

# ==========================
# Gemini Configuration
# ==========================

genai.configure(api_key="YOUR_API_KEY")

model = genai.GenerativeModel("gemini-2.5-flash")

# ==========================
# Load ChromaDB
# ==========================

@st.cache_resource
def load_collection():

    db_path = os.path.abspath("./chroma_db")

    client = chromadb.PersistentClient(path=db_path)

    collection = client.get_or_create_collection(
        name="airflow_docs"
    )

    return collection

collection = load_collection()

# ==========================
# Load Embedding Model
# ==========================

@st.cache_resource
def load_embedding_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

embedding_model = load_embedding_model()

# ==========================
# UI
# ==========================

st.title("🚀 AI-Powered Airflow Assistant")

st.write(
    "Ask questions about Apache Airflow, DAGs, workflow orchestration, "
    "and generate Airflow DAG code."
)

question = st.text_input(
    "Ask a question",
    placeholder="Example: Create an Airflow DAG with extract, transform and load tasks"
)

# ==========================
# Submit
# ==========================

if st.button("Submit"):

    if not question.strip():
        st.warning("Please enter a question.")
        st.stop()

    try:

        with st.spinner("Searching documentation..."):

            query_embedding = embedding_model.encode(question).tolist()

            results = collection.query(
                query_embeddings=[query_embedding],
                n_results=3
            )

            context = "\n\n".join(results["documents"][0])

            prompt = f"""
You are an Apache Airflow expert.

Use the context below to answer the user's question.

Context:
{context}

Question:
{question}

Provide a detailed answer.
"""

            response = model.generate_content(prompt)

        st.success("Answer Generated")

        st.subheader("Answer")

        st.write(response.text)

    except Exception as e:
        st.error(f"Error: {e}")