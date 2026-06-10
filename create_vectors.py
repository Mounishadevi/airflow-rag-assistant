from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import chromadb

# Read PDF
pdf = PdfReader("airflow.pdf")

text = ""

for page in pdf.pages:
    if page.extract_text():
        text += page.extract_text()

# Split into chunks
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

chunks = splitter.split_text(text)

print("Chunks created:", len(chunks))

# Create embeddings
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

embeddings = embedding_model.encode(chunks).tolist()

print("Embeddings created:", len(embeddings))

# Store in ChromaDB
client = chromadb.PersistentClient(path="./chroma_db")

collection = client.get_or_create_collection(
    name="airflow_docs"
)

# Clear old data (optional)
try:
    client.delete_collection("airflow_docs")
except:
    pass

collection = client.get_or_create_collection(
    name="airflow_docs"
)

# Add chunks
for i, chunk in enumerate(chunks):
    collection.add(
        documents=[chunk],
        embeddings=[embeddings[i]],
        ids=[str(i)]
    )

print("Stored in ChromaDB successfully!")