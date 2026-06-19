import fitz
import os

SOP_FOLDER = r"C:\Users\HP\Documents\bluephoenix-regulatory-ai\data\sops"

for file in os.listdir(SOP_FOLDER):

    if file.endswith(".docx"):

        doc = fitz.open(os.path.join(SOP_FOLDER, file))

        text = ""

        for page in doc:
            text += page.get_text()

        output_file = file.replace(".docx", ".txt")

        with open(output_file, "w", encoding="utf-8") as f:
            f.write(text)

        print(f"Done: {output_file}")