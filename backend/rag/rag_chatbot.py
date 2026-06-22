import os
import sys

# =====================================================================
# 1. ENVIRONMENT & WORKSPACE CONFIGURATION
# =====================================================================

ROOT_PATH = r"C:\Users\HP\Documents\bluephoenix-regulatory-ai"
BACKEND_PATH = os.path.join(ROOT_PATH, "backend")

# Ensure internal custom packages can be imported properly from anywhere
for path in [ROOT_PATH, BACKEND_PATH]:
    if path not in sys.path:
        sys.path.append(path)

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate

DB_FAISS_PATH = os.path.join(ROOT_PATH, "data", "faiss_index")


# =====================================================================
# 2. SYSTEM CORE INITIALIZERS
# =====================================================================

def initialize_rag_system():
    """
    Loads text embeddings, local FAISS indexes, and connection parameters
    for Ollama once up front so execution inside the chat loop stays fast.
    """
    # Mathematical text coordinate vector model
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={'device': 'cpu'},
        encode_kwargs={'normalize_embeddings': True}
    )
    
    # Load vector file grid completely offline
    db = FAISS.load_local(
        DB_FAISS_PATH, 
        embeddings, 
        allow_dangerous_deserialization=True
    )
    
    # Target local Llama 3 model weights running on your machine
    local_llm = ChatOllama(
        model="llama3:8b", 
        temperature=0.0
    )
    
    return db, local_llm


def extract_search_constraints(user_question, db_instance):
    """
    Parses user query text against indexed system metadata to dynamically 
    route searches without hardcoded lists.
    """
    cleaned_question = user_question.lower().replace("-", " ").replace("_", " ")
    question_words = set(cleaned_question.split())

    best_match_identifier = None
    max_overlap_score = 0
    unique_identifiers = set(doc_obj.metadata.get("doc_identifier", "").lower() for doc_obj in db_instance.docstore._dict.values())
    
    # Check for specific document file matches (e.g., "SOP 005")
    for identifier in unique_identifiers:
        if not identifier:
            continue
        id_words = set(identifier.replace("-", " ").replace("_", " ").split())
        overlap = question_words.intersection(id_words)
        if len(overlap) > max_overlap_score:
            max_overlap_score = len(overlap)
            best_match_identifier = identifier

    if max_overlap_score >= 2:
        for doc_obj in db_instance.docstore._dict.values():
            if doc_obj.metadata.get("doc_identifier", "").lower() == best_match_identifier:
                return {"doc_identifier": doc_obj.metadata["doc_identifier"]}

    # Fallback to broad document type categorization (e.g., "ISO", "CRM")
    unique_types = set(doc_obj.metadata.get("doc_type", "").lower() for doc_obj in db_instance.docstore._dict.values())
    for d_type in unique_types:
        if d_type in question_words:
            for doc_obj in db_instance.docstore._dict.values():
                if doc_obj.metadata.get("doc_type", "").lower() == d_type:
                    return {"doc_type": doc_obj.metadata["doc_type"]}
                    
    return None


# =====================================================================
# 3. INTERACTIVE CHAT ENGINE LIFECYCLE
# =====================================================================

def start_interactive_session():
    """Runs the main terminal conversational interface loop."""
    db, local_llm = initialize_rag_system()

    # Clear out terminal clutter upon initialization startup
    os.system('cls' if os.name == 'nt' else 'clear')
    print("BluePhoenix Regulatory AI Chat Terminal")
    print("Type your question below. Type 'exit' or 'quit' to close.\n")
    
    while True:
        user_question = input("User Query: ")
        
        # Validation checks to terminate or skip empty loops
        if user_question.strip().lower() in ['exit', 'quit']:
            print("\nClosing AI session.")
            break
        if not user_question.strip():
            continue
            
        # Minimalist processing message tracker
        print("Processing query, please wait...", end="", flush=True)
            
        # Execute routing optimization engine
        filter_dict = extract_search_constraints(user_question, db)

        # Database Retrieval (Targeted vs Global)
        if filter_dict:
            matching_docs = db.similarity_search(user_question, k=4, filter=filter_dict)
        else:
            matching_docs = db.similarity_search(user_question, k=4)
            
        # Fallback safeguard in case filters are overly strict
        if not matching_docs and filter_dict:
            matching_docs = db.similarity_search(user_question, k=4)

        # Immediate "Not Found" code safeguard if context index is entirely empty
        if not matching_docs or all(len(doc.page_content.strip()) == 0 for doc in matching_docs):
            print("\r" + " " * 40 + "\r", end="", flush=True) # Clear loading text
            print("Response:\nRequested information or document asset not found in the current system database.\n")
            continue

        # Assemble extracted structural text context
        context_text = "\n\n".join([
            f"[Source Asset: {doc.metadata['file_name']}]\n{doc.page_content}" 
            for doc in matching_docs
        ])
        
        # System instructions template for strict factual boundaries
        system_instruction = (
            "You are the advanced BluePhoenix Regulatory AI Engine. Your task is to accurately answer "
            "the user's question using ONLY the verified corporate context snippets provided below.\n"
            "Always state the file asset names you used to extract your answer.\n"
            "If the context does not contain the answer, state clearly that the information "
            "is not present within current indexed documentation assets.\n\n"
            "VERIFIED ASSET CONTEXT:\n{context}"
        )
        prompt_template = ChatPromptTemplate.from_messages([
            ("system", system_instruction),
            ("human", "{question}")
        ])
        
        # Format the bundle and ship it to Llama 3
        final_prompt = prompt_template.format_messages(context=context_text, question=user_question)
        ai_response = local_llm.invoke(final_prompt)
        
        # Carriage return hack: erases the loading line completely before showing response
        print("\r" + " " * 40 + "\r", end="", flush=True)
        
        print(f"Response:\n{ai_response.content}\n")


if __name__ == "__main__":
    start_interactive_session()