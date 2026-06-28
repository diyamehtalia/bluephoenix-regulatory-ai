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

def generate_local_embeddings():
    """Generates 384-dimension semantic vectors via the CPU model completely offline."""
    documents = chunk_all_documents()
    if not documents:
        print("No documents found to process.")
        return None, None

    texts_to_embed = [doc.page_content for doc in documents]
    
    embeddings_pipeline = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={'device': 'cpu'},
        encode_kwargs={'normalize_embeddings': True}
    )
    
    vector_embeddings = embeddings_pipeline.embed_documents(texts_to_embed)
    return vector_embeddings, documents

if __name__ == "__main__":
    vectors, docs = generate_local_embeddings()
    if vectors:
        print(f"Embedding Generation Complete: Processed {len(vectors)} multidimensional vectors.")