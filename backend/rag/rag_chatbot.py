import os
import sys

# =====================================================================
# 1. ENVIRONMENT & WORKSPACE CONFIGURATION
# =====================================================================

ROOT_PATH = r"C:\Users\jalpa\OneDrive\Desktop\bluephoenix-regulatory-ai"
BACKEND_PATH = os.path.join(ROOT_PATH, "backend")

for path in [ROOT_PATH, BACKEND_PATH]:
    if path not in sys.path:
        sys.path.append(path)

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from rank_bm25 import BM25Okapi

DB_FAISS_PATH = os.path.join(ROOT_PATH, "data", "faiss_index")


# =====================================================================
# 2. SYSTEM HYBRID SEARCH ENGINE INITIALIZER
# =====================================================================

class HybridRetriever:
    """Combines semantic FAISS matching with exact token BM25 keyword matching."""
    def __init__(self, db):
        self.db = db
        
        # Pull all documents directly from the underlying FAISS memory store
        self.all_docs = list(db.docstore._dict.values())
        
        # Tokenize the entire document asset cache for the BM25 keyword index
        tokenized_corpus = [doc.page_content.lower().split() for doc in self.all_docs]
        self.bm25 = BM25Okapi(tokenized_corpus)

    def search(self, query, k=4, filter_dict=None):
        # Apply metadata pre-filtering if a document target constraint was intercepted
        filtered_corpus = self.all_docs
        if filter_dict:
            filtered_corpus = [
                doc for doc in self.all_docs 
                if all(doc.metadata.get(key) == val for key, val in filter_dict.items())
            ]

        if not filtered_corpus:
            return []

        # 1. Execute Semantic Search via FAISS
        semantic_results = self.db.similarity_search(query, k=min(k*2, len(filtered_corpus)), filter=filter_dict)
        
        # 2. Execute Precise Keyword Search via BM25
        tokenized_query = query.lower().split()
        bm25_scores = self.bm25.get_scores(tokenized_query)
        
        keyword_results = sorted(
            filtered_corpus, 
            key=lambda d: bm25_scores[self.all_docs.index(d)], 
            reverse=True
        )[:min(k*2, len(filtered_corpus))]

        # 3. Reciprocal Rank Fusion (RRF) Re-Ranking Algorithm
        # Track by unique page content string combined with file name to ensure hashability
        rrf_scores = {}
        doc_map = {} # Maps the unique string identifier back to the actual Document object
        
        def add_rrf_rank(results_list):
            for rank, doc in enumerate(results_list):
                doc_key = f"{doc.metadata.get('file_name', '')}_{doc.metadata.get('chunk_id', 0)}"
                doc_map[doc_key] = doc
                
                if doc_key not in rrf_scores:
                    rrf_scores[doc_key] = 0.0
                rrf_scores[doc_key] += 1.0 / (60.0 + (rank + 1))

        add_rrf_rank(semantic_results)
        add_rrf_rank(keyword_results)

        # Sort based on the combined hybrid RRF ranking scores and pull the actual Document objects
        final_ranked_keys = sorted(rrf_scores.keys(), key=lambda k: rrf_scores[k], reverse=True)
        return [doc_map[key] for key in final_ranked_keys[:k]]


def initialize_rag_system():
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={'device': 'cpu'},
        encode_kwargs={'normalize_embeddings': True}
    )
    db = FAISS.load_local(DB_FAISS_PATH, embeddings, allow_dangerous_deserialization=True)
    local_llm = ChatOllama(
    model="phi3:mini",
    temperature=0.0
)
    
    # Initialize the customized hybrid retriever frame wrapper
    hybrid_retriever = HybridRetriever(db)
    return db, hybrid_retriever, local_llm


def extract_search_constraints(user_question, db_instance):
    cleaned_question = user_question.lower().replace("-", " ").replace("_", " ")
    question_words = set(cleaned_question.split())

    best_match_identifier = None
    max_overlap_score = 0
    unique_identifiers = set(doc_obj.metadata.get("doc_identifier", "").lower() for doc_obj in db_instance.docstore._dict.values())
    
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
    db, hybrid_retriever, local_llm = initialize_rag_system()

    os.system('cls' if os.name == 'nt' else 'clear')
    print("BluePhoenix Regulatory AI Chat Terminal")
    print("Type your question below. Type 'exit' or 'quit' to close.\n")
    
    while True:
        user_question = input("User Query: ")
        
        if user_question.strip().lower() in ['exit', 'quit']:
            print("\nClosing AI session.")
            break
        if not user_question.strip():
            continue
            
        print("Processing query, please wait...", end="", flush=True)
            
        filter_dict = extract_search_constraints(user_question, db)

        # Execute Hybrid Multi-Vector Semantic & BM25 Keyword Search Retrieval
        matching_docs = hybrid_retriever.search(user_question, k=4, filter_dict=filter_dict)

        if not matching_docs or all(len(doc.page_content.strip()) == 0 for doc in matching_docs):
            print("\r" + " " * 40 + "\r", end="", flush=True)
            print("Response:\nRequested information or document asset not found in the current system database.\n")
            continue

        context_text = "\n\n".join([
            f"[Source Asset: {doc.metadata['file_name']}]\n{doc.page_content}" 
            for doc in matching_docs
        ])
        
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
        
        final_prompt = prompt_template.format_messages(context=context_text, question=user_question)
        
        print("\r" + " " * 40 + "\r", end="", flush=True)
        print("Response:")
        
        for chunk in local_llm.stream(final_prompt):
            print(chunk.content, end="", flush=True)
            
        print("\n")


if __name__ == "__main__":
    start_interactive_session()