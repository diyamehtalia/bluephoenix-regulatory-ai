import os
import sys

# =====================================================================
# ENVIRONMENT & WORKSPACE CONFIGURATION
# =====================================================================
ROOT_PATH = r"C:\Users\jalpa\OneDrive\Desktop\bluephoenix-regulatory-ai"
BACKEND_PATH = os.path.join(ROOT_PATH, "backend")

for path in [ROOT_PATH, BACKEND_PATH]:
    if path not in sys.path:
        sys.path.append(path)

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

DB_FAISS_PATH = os.path.join(ROOT_PATH, "data", "faiss_index")

def test_isolated_query(query_text: str):
    """Calculates basic vector mathematical matches for system performance validation."""
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={'device': 'cpu'},
        encode_kwargs={'normalize_embeddings': True}
    )
    
    if not os.path.exists(DB_FAISS_PATH):
        print("Vector storage database index not found. Run store_vectors.py first.")
        return

    db = FAISS.load_local(DB_FAISS_PATH, embeddings, allow_dangerous_deserialization=True)
    results = db.similarity_search(query_text, k=2)
    
    print(f"\nQuery: {query_text}")
    print("Top Mathematical Context Matches Found:")
    
    for i, doc in enumerate(results):
        print(f"\n[{i+1}] Source: {doc.metadata['file_name']}")
        print(f"Content: {doc.page_content.strip()}")

if __name__ == "__main__":
    test_isolated_query("What is the purpose of the document control procedure?")