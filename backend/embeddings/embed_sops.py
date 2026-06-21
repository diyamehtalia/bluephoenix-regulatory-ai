import os
import sys

# # 1. Define your exact workspace root path explicitly
ROOT_PATH = r"C:\Users\HP\Documents\bluephoenix-regulatory-ai"
BACKEND_PATH = os.path.join(ROOT_PATH, "backend")

# # 2. Append both to sys.path so Python can seamlessly look inside 'backend' or the root
for path in [ROOT_PATH, BACKEND_PATH]:
    if path not in sys.path:
        sys.path.append(path)

# # 3. Map to your singular 'chunk_sop' filename to remove the warning line
from backend.chunking.chunk_sop import chunk_all_sops
from langchain_huggingface import HuggingFaceEmbeddings

def generate_local_embeddings():
    # 1. Fetch your chunked LangChain Document objects from Phase 2
    print("📋 Retrieving chunked documents...")
    documents = chunk_all_sops()
    
    if not documents:
        print("⚠️ No documents found to embed. Exiting.")
        return

     # 2. Extract just the raw text string from each Document object for the embedding model
    texts_to_embed = [doc.page_content for doc in documents]
    
    print(f"\nInitializing Local Embedding Model via CPU...")
    model_name = "sentence-transformers/all-MiniLM-L6-v2"
    model_kwargs = {'device': 'cpu'}
    encode_kwargs = {'normalize_embeddings': True}
    
    embeddings_pipeline = HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs=model_kwargs,
        encode_kwargs=encode_kwargs
    )
    
    print("Generating vectors across text chunks (running offline)...")
    vector_embeddings = embeddings_pipeline.embed_documents(texts_to_embed)
    
    print("-" * 50)
    print(f"✅ Phase 3 Complete: Generated {len(vector_embeddings)} vector arrays.")
    print(f"Vector Dimensions: {len(vector_embeddings[0])} dimensions per chunk.")
    print(f"Sample Vector Coordinates (First 5 values of Chunk 0): {vector_embeddings[0][:5]}")
    print("-" * 50)
    
    return vector_embeddings, documents

if __name__ == "__main__":
    generate_local_embeddings()