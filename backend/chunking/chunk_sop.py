import os
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

# Absolute paths based on your clean directory setup
EXTRACTED_FOLDER = r"C:\Users\HP\Documents\bluephoenix-regulatory-ai\data\extracted_text"

def chunk_all_sops():
    if not os.path.exists(EXTRACTED_FOLDER):
        print(f"⚠️ Directory not found: {EXTRACTED_FOLDER}")
        return

    # Smart compliance separators: respects structural boundaries first
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,       # Optimized size for granular regulatory mapping
        chunk_overlap=100,     # Preserves context between connected clauses
        separators=["\nPurpose:\n", "\nScope:\n", "\nProcedure:\n", "\n\n", "\n", " "]
    )

    all_chunked_docs = []
    text_files = [f for f in os.listdir(EXTRACTED_FOLDER) if f.endswith(".txt")]

    print(f"Parsing {len(text_files)} extracted files found in directory...")
    print("-" * 50)

    for file_name in text_files:
        file_path = os.path.join(EXTRACTED_FOLDER, file_name)
        
        with open(file_path, "r", encoding="utf-8") as f:
            text = f.read()

        # Generate structural text splits
        chunks = splitter.split_text(text)
        
        # Convert raw text strings into LangChain Document objects with Audit Metadata
        for index, chunk_text in enumerate(chunks):
            doc = Document(
                page_content=chunk_text,
                metadata={
                    "source": file_name,
                    "chunk_id": index,
                    "sop_id": file_name.split()[1] if len(file_name.split()) > 1 else "UNK", 
                    "organization": "Blue Phoenix Technologies Pvt Ltd"
                }
            )
            all_chunked_docs.append(doc)
            
        print(f"🧩 {file_name} -> Split into {len(chunks)} metadata-tagged chunks.")

    print("-" * 50)
    print(f"{len(all_chunked_docs)} total document chunks ready for embedding.")
    return all_chunked_docs

if __name__ == "__main__":
    processed_documents = chunk_all_sops()