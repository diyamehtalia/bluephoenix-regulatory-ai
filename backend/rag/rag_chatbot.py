import os
import sys

# Absolute workspace configuration path alignment
ROOT_PATH = r"C:\Users\HP\Documents\bluephoenix-regulatory-ai"
BACKEND_PATH = os.path.join(ROOT_PATH, "backend")

for path in [ROOT_PATH, BACKEND_PATH]:
    if path not in sys.path:
        sys.path.append(path)

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate

DB_FAISS_PATH = os.path.join(ROOT_PATH, "data", "faiss_index")

def run_bluephoenix_rag(user_question: str):
    print(f"\n❓ Question: {user_question}")
    
    # 1. Initialize the same local embedding pipeline
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={'device': 'cpu'},
        encode_kwargs={'normalize_embeddings': True}
    )
    
    # 2. Load the vector database index from disk
    db = FAISS.load_local(DB_FAISS_PATH, embeddings, allow_dangerous_deserialization=True)
    
    # 3. Pull the top 3 most relevant textual paragraphs (k=3 for better context depth)
    print("⏳ Searching local vector index for matching clauses...")
    matching_docs = db.similarity_search(user_question, k=3)
    
    # 4. Extract and combine the text contents from the retrieved document objects
    context_text = "\n\n".join([f"[Source: {doc.metadata['source']} | Chunk: {doc.metadata['chunk_id']}]\n{doc.page_content}" for doc in matching_docs])
    
    # 5. Define the strict instruction template for the AI
    # This prevents the LLM from hallucinating or using general public internet data.
    system_instruction = (
        "You are the advanced BluePhoenix Regulatory AI Assistant. Your task is to answer "
        "the user's question using ONLY the verified context snippets provided below. "
        "If the context does not contain the answer, state clearly that the information "
        "is not present in the current SOP database.\n\n"
        "VERIFIED CONTEXT:\n{context}"
    )
    
    prompt_template = ChatPromptTemplate.from_messages([
        ("system", system_instruction),
        ("human", "{question}")
    ])
    
    # 6. Establish connection to your local Ollama server running Llama 3
    print("🧠 Booting local Llama 3 model weights into system RAM...")
    local_llm = ChatOllama(
        model="llama3:8b",
        temperature=0.0  # Temperature=0.0 forces the model to be strict, factual, and non-creative
    )
    
    # 7. Format the prompt and send it to the local model
    final_prompt = prompt_template.format_messages(context=context_text, question=user_question)
    
    print("⏳ Generating structured regulatory response...")
    ai_response = local_llm.invoke(final_prompt)
    
    print("\n✨ BluePhoenix AI Response:")
    print("=" * 70)
    print(ai_response.content)
    print("=" * 70)

if __name__ == "__main__":
    # Test question targeting your internal SOP documents explicitly
    query = "Who is responsible for the overall control of documents and what are their duties?"
    run_bluephoenix_rag(query)