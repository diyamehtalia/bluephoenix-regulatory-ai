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

from backend.chunking.chunk_sop import chunk_all_documents
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

DB_FAISS_PATH = os.path.join(ROOT_PATH, "data", "faiss_index")

def build_local_vector_db():
    """Assembles data fragments and structures your local global FAISS index asset."""
    print("Processing available textual assets...")
    documents = chunk_all_documents()
    
    if not documents:
        print("No structural database elements found to process.")
        return

    print("Initializing offline embedding tracking model...")
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={'device': 'cpu'},
        encode_kwargs={'normalize_embeddings': True}
    )

    print("Constructing global system FAISS Index frame...")
    db = FAISS.from_documents(documents, embeddings)
    
    print("Writing index databases to storage drive...")
    db.save_local(DB_FAISS_PATH)
    
    print("System vector core update successfully finalized.")

if __name__ == "__main__":
    build_local_vector_db()