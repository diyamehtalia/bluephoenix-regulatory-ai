import fitz
import os


SOP_FOLDER = r"C:\Users\HP\Documents\bluephoenix-regulatory-ai\data\sops"
OUTPUT_FOLDER = r"C:\Users\HP\Documents\bluephoenix-regulatory-ai\data\extracted_text"

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

print("Reading from:", SOP_FOLDER)
print("Saving text files to:", OUTPUT_FOLDER)
print("-" * 40)

for file in os.listdir(SOP_FOLDER):
    
    if file.endswith(".docx") or file.endswith(".pdf"):
              
        doc = fitz.open(os.path.join(SOP_FOLDER, file))
        text = ""
       
        for page in doc:
            text += page.get_text()

        base_name = os.path.splitext(file)[0]
        output_file_name = f"{base_name}.txt"

        full_output_path = os.path.join(OUTPUT_FOLDER, output_file_name)

        with open(full_output_path, "w", encoding="utf-8") as f:
            f.write(text)

        print(f"✅ Successfully stored: {output_file_name}")

print("-" * 40)
print(f"All extractions are now securely stored in: {OUTPUT_FOLDER}")