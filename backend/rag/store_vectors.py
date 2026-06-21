import os
import sys

# absolute path mapping to ensure internal modules import correctly
ROOT_PATH = r"C:\Users\HP\Documents\bluephoenix-regulatory-ai"
BACKEND_PATH = os.path.join(ROOT_PATH, "backend")

for path in [ROOT_PATH, BACKEND_PATH]:
    if path not in sys.path:
        sys.path.append(path)

from backend.chunking.chunk_sop import chunk_all_sops
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# Define where we want to save our local vector database folder
DB_FAISS_PATH = os.path.join(ROOT_PATH, "data", "faiss_index")

def build_local_vector_db():
    print("📋 Phase 1 & 2: Chunking files dynamically...")
    documents = chunk_all_sops()
    
    if not documents:
        print("⚠️ No structural documents found to index.")
        return

    print("\n🧠 Phase 3: Initializing local embedding pipeline (all-MiniLM-L6-v2)...")
    model_name = "sentence-transformers/all-MiniLM-L6-v2"
    embeddings = HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={'device': 'cpu'},
        encode_kwargs={'normalize_embeddings': True}
    )

    print("\n💾 Phase 4: Constructing FAISS Vector Index and binding Metadata...")
    # FAISS will take your text chunks, convert them to vectors using the embedding pipeline,
    # and map them tightly alongside their metadata tags (source, sop_id, chunk_id).
    db = FAISS.from_documents(documents, embeddings)
    
    print(f"⏳ Saving vector database index locally to: {DB_FAISS_PATH}")
    # This writes a binary index file and a serialized metadata file to your data folder permanently
    db.save_local(DB_FAISS_PATH)
    
    print("-" * 50)
    print("✅ Phase 4 Complete: Vector database built and locked securely on disk!")
    print("-" * 50)
    
    return db

if __name__ == "__main__":
    build_local_vector_db()