import os
import fitz  # PyMuPDF

# =====================================================================
# ENVIRONMENT & WORKSPACE CONFIGURATION
# =====================================================================
ROOT_PATH = r"C:\Users\jalpa\OneDrive\Desktop\bluephoenix-regulatory-ai"
SOP_FOLDER = os.path.join(ROOT_PATH, "data", "sops")
OUTPUT_FOLDER = os.path.join(ROOT_PATH, "data", "extracted_text")

def extract_raw_text():
    """Converts local PDFs and DOCX files into raw text assets cleanly."""
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    
    source_files = [f for f in os.listdir(SOP_FOLDER) if f.endswith((".docx", ".pdf"))]
    if not source_files:
        print("No documents found to parse.")
        return

    print(f"Parsing {len(source_files)} source files...")
    
    for file in source_files:
        doc = fitz.open(os.path.join(SOP_FOLDER, file))
        text = ""  
        for page in doc:
            text += page.get_text()

        # Generate clean text asset outputs
        base_name = os.path.splitext(file)[0]
        full_output_path = os.path.join(OUTPUT_FOLDER, f"{base_name}.txt")

        with open(full_output_path, "w", encoding="utf-8") as f:
            f.write(text)

    print("All file text extractions completed and stored securely.")

if __name__ == "__main__":
    extract_raw_text()