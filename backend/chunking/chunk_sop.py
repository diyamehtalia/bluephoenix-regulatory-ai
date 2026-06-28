import os
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

# =====================================================================
# ENVIRONMENT & WORKSPACE CONFIGURATION
# =====================================================================
ROOT_PATH = r"C:\Users\jalpa\OneDrive\Desktop\bluephoenix-regulatory-ai"
EXTRACTED_FOLDER = os.path.join(ROOT_PATH, "data", "extracted_text")

def chunk_all_documents():
    """
    Splits any unformatted corporate text asset into optimized 
    overlapping chunks tracking explicit file identifiers.
    """
    if not os.path.exists(EXTRACTED_FOLDER):
        return []

    # Dynamic structural separator breakdown rules
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=600,       
        chunk_overlap=120,     
        separators=["\n\n", "\n", ". ", " ", ""]
    )

    all_chunked_docs = []
    text_files = [f for f in os.listdir(EXTRACTED_FOLDER) if f.endswith(".txt")]

    for file_name in text_files:
        file_path = os.path.join(EXTRACTED_FOLDER, file_name)
        
        with open(file_path, "r", encoding="utf-8") as f:
            text = f.read()

        chunks = splitter.split_text(text)
        
        # Infer dynamic categorizations directly from filename string structures
        base_name = os.path.splitext(file_name)[0]
        name_parts = base_name.replace("-", " ").replace("_", " ").split()
        doc_type = name_parts[0].upper() if len(name_parts) > 0 else "GENERIC"

        for index, chunk_text in enumerate(chunks):
            doc = Document(
                page_content=chunk_text,
                metadata={
                    "file_name": file_name,          
                    "chunk_id": index,               
                    "doc_type": doc_type,            
                    "doc_identifier": base_name,     
                    "organization": "Blue Phoenix Technologies Pvt Ltd"
                }
            )
            all_chunked_docs.append(doc)
            
    return all_chunked_docs

if __name__ == "__main__":
    docs = chunk_all_documents()
    print(f"Processed {len(docs)} document chunks successfully.")