import os
import sys

ROOT_PATH = r"C:\Users\HP\Documents\bluephoenix-regulatory-ai"
BACKEND_PATH = os.path.join(ROOT_PATH, "backend")

for path in [ROOT_PATH, BACKEND_PATH]:
    if path not in sys.path:
        sys.path.append(path)

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

DB_FAISS_PATH = os.path.join(ROOT_PATH, "data", "faiss_index")

def search_regulatory_knowledge(query_text: str):
    print(f"🔍 User Question: '{query_text}'")
    
    # 1. Initialize the exact same embedding model used to build the database
    model_name = "sentence-transformers/all-MiniLM-L6-v2"
    embeddings = HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={'device': 'cpu'},
        encode_kwargs={'normalize_embeddings': True}
    )
    
    # 2. Load the vector database index off your local hard drive completely offline
    db = FAISS.load_local(DB_FAISS_PATH, embeddings, allow_dangerous_deserialization=True)
    
    # 3. Perform Cosine Similarity Search to pull the top 2 closest matching text chunks
    print("⏳ Calculating geometric vector distance across the 108 index targets...")
    results = db.similarity_search(query_text, k=2)
    
    print("\n🎯 Top Matching Structural Segments Retrieved:")
    print("-" * 60)
    for i, doc in enumerate(results):
        print(f"📍 Match #{i+1}")
        print(f"📄 Source File: {doc.metadata['source']}")
        print(f"🆔 Chunk ID: {doc.metadata['chunk_id']}")
        print(f"📝 Content Snippet:\n{doc.page_content.strip()}")
        print("-" * 60)

if __name__ == "__main__":
    # Test question matching themes inside your extracted text files
    test_query = "What is the purpose of the document control procedure?"
    search_regulatory_knowledge(test_query)