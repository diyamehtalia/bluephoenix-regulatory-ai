print(">>> THIS IS THE EXCEL GENERATOR <<<")
import os
from openpyxl import Workbook
from openpyxl.styles import Font, Border, Side, Alignment
from openpyxl.drawing.image import Image

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_ollama import ChatOllama

from openpyxl.styles import Font, Border, Side, Alignment, PatternFill

header_fill = PatternFill(
    fill_type="solid",
    start_color="1F4E78",
    end_color="1F4E78"
)

section_fill = PatternFill(
    fill_type="solid",
    start_color="D9EAD3",
    end_color="D9EAD3"
)


ROOT_PATH = r"C:\Users\jalpa\OneDrive\Desktop\bluephoenix-regulatory-ai"

DB_FAISS_PATH = os.path.join(
    ROOT_PATH,
    "data",
    "faiss_index"
)

print("Loading vector database...")

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

db = FAISS.load_local(
    DB_FAISS_PATH,
    embeddings,
    allow_dangerous_deserialization=True
)

llm = ChatOllama(
    model="phi3:mini",
    temperature=0.0
)

topic = input(
    "\nEnter training topic: "
)

docs = db.max_marginal_relevance_search(
    topic,
    k=12,
    fetch_k=40
)

context_parts = []

for doc in docs:
    text = doc.page_content.strip()

    if len(text) > 120:
        source = doc.metadata.get("file_name", "Unknown Document")
        context_parts.append(f"Source: {source}\n{text}")

context = "\n\n".join(context_parts)

prompt = f"""
You are a Senior Regulatory Affairs and Quality Management Documentation Expert.

Your task is to prepare a professional employee Training Record Form using ONLY the retrieved SOP and ISO documents.

STRICT RULES

1. Never use external knowledge.
2. Never invent SOP numbers, ISO clauses, employee names or departments.
3. Never guess missing information.
4. If any information is unavailable, write exactly:
"Not available in source documents."
5. Give highest priority to ISO 13485 requirements.
6. Use SOP information only if it exists in the retrieved context.
7. Do not mention words like "implied", "probably", "likely", or "assumed".
8. Keep the language professional and suitable for a Quality Management System.

For every section:

Subject
• Maximum 2 lines.

Document Info
- List ONLY the document names or document numbers found in the retrieved context.
- Do NOT describe the documents.
- Do NOT invent document numbers.

Objectives of Training
• Write exactly 5 bullet points.
- Start every point with one of these verbs:
• Understand document retention
• Ensure compliance
• Maintain controlled records
• Follow revision procedures
• Apply SOP requirements
- Each point should be one concise sentence.
- Do not repeat the same idea.

Description of Training
- Maximum 80 words.
- Explain the purpose of the training.
- Explain the scope.
- Mention employee responsibilities.
- Mention regulatory compliance.
- Do NOT repeat the objectives.
- Do NOT mention Trainer or Venue.


Retrieved Context
-----------------------------
{context}
-----------------------------

Training Topic:
{topic}
"""
print("\nGenerating training document...\n")

response = llm.invoke(prompt)

lines = response.content.strip().splitlines()

subject = ""
doc_info = ""
objective = ""
description = ""

current = ""

for line in lines:

    if line.startswith("Subject"):
        current = "subject"
        subject = line.replace("Subject:", "").strip()

    elif line.startswith("Document Info"):
        current = "doc"
        doc_info = line.replace("Document Info:", "").strip()

    elif line.startswith("Objectives"):
        current = "obj"
        objective = line.replace("Objectives of Training:", "").strip()

    elif line.startswith("Description"):
        current = "desc"
        description = line.replace("Description of Training:", "").strip()

    else:

        if current == "subject":
            subject += " " + line.strip()

        elif current == "doc":
            doc_info += " " + line.strip()

        elif current == "obj":
            objective += " " + line.strip()

        elif current == "desc":
            description += " " + line.strip()
            
            
# ============================
# CHOOSE OUTPUT FORMAT
# ============================

print("\nChoose Output Format:")
print("1. Word (.docx)")
print("2. Excel (.xlsx)")

choice = input("\nEnter choice: ")  



# ============================
# CREATE OUTPUT FOLDER
# ============================

output_folder = os.path.join(ROOT_PATH, "generated_training_docs")
os.makedirs(output_folder, exist_ok=True)

if choice == "2":

# ============================
# CREATE EXCEL WORKBOOK
# ============================

    wb = Workbook()
    ws = wb.active
    ws.title = "Training Record"

    # ============================
    # COMPANY HEADER
    # ============================

    # Column Widths
    ws.column_dimensions["A"].width = 18
    ws.column_dimensions["B"].width = 28
    ws.column_dimensions["C"].width = 18
    ws.column_dimensions["D"].width = 18
    ws.column_dimensions["E"].width = 18

    # Row Heights
    ws.row_dimensions[1].height = 40
    ws.row_dimensions[2].height = 35

    # Insert Logo
    logo_path = os.path.join(ROOT_PATH, "logo_bp.jpg")

    logo = Image(logo_path)
    logo.width = 120
    logo.height = 60

    ws.add_image(logo, "A1")
    ws.row_dimensions[1].height = 55

    # Company Name
    ws.merge_cells("B1:E1")

    cell = ws["B1"]
    cell.value = "BLUE PHOENIX TECHNOLOGIES PVT LTD."
    cell.font = Font(
        size=18,
        bold=True,
        color="FFFFFF"
    )

    cell.fill = header_fill
    cell.alignment = Alignment(horizontal="center", vertical="center")

    # Second Row
    ws["A2"] = "DOCUMENT TITLE"
    ws["B2"] = "Document No."
    ws["C2"] = "Revision No."
    ws["D2"] = "Page No."

    # Third Row
    ws["A3"] = "TRAINING RECORD FORM"
    ws["B3"] = "BP/FRM 002/001"
    ws["C3"] = "00"
    ws["D3"] = "1 of 2"

    for cell in ["A2","B2","C2","D2"]:
        ws[cell].font = Font(bold=True, color="FFFFFF")
        ws[cell].fill = header_fill

    thin = Side(style="thin")

    border = Border(
        left=thin,
        right=thin,
        top=thin,
        bottom=thin
    )

    for row in ws.iter_rows(min_row=1, max_row=3, min_col=1, max_col=5):

        for cell in row:

            cell.border = border
            cell.alignment = Alignment(
                horizontal="center",
                vertical="center",
                wrap_text=True
            )
            
    # ============================
    # INFORMATION ABOUT TRAININGS
    # ============================

    start_row = 5

    # Section Heading
    ws.merge_cells(f"A{start_row}:E{start_row}")
    ws[f"A{start_row}"] = "Information about Trainings"
    ws[f"A{start_row}"].fill = section_fill
    ws[f"A{start_row}"].font = Font(size=16, bold=True)
    ws[f"A{start_row}"].alignment = Alignment(
        horizontal="center",
        vertical="center"
    )

    for col in ["A", "B", "C", "D", "E"]:
        ws[f"{col}{start_row}"].border = border

    ws.row_dimensions[start_row].height = 25

    start_row += 1

    labels = [
        "Subject",
        "Document Info",
        "Date Duration",
        "Venue",
        "Objectives of Training",
        "Description of Training"
    ]

    values = [
        subject,
        doc_info,
        "",
        "Blue Phoenix Technologies Pvt Ltd",
        objective,
        description
    ]

    for i in range(len(labels)):

        row = start_row + i

        # Left column
        ws[f"A{row}"] = labels[i]
        ws[f"A{row}"].font = Font(
        name="Calibri",
        size=11,
        bold=True
    )
        ws[f"A{row}"].alignment = Alignment(
            horizontal="left",
            vertical="top",
            wrap_text=True
        )

        # Merge B:E for values
        ws.merge_cells(f"B{row}:E{row}")

        ws[f"B{row}"] = values[i]
        ws[f"B{row}"].alignment = Alignment(
            horizontal="left",
            vertical="top",
            wrap_text=True
        )

        # Borders
        for col in ["A", "B", "C", "D", "E"]:
            ws[f"{col}{row}"].border = border

    # Adjust row heights
    ws.row_dimensions[start_row].height = 35
    ws.row_dimensions[start_row + 1].height = 35
    ws.row_dimensions[start_row + 2].height = 25
    ws.row_dimensions[start_row + 3].height = 25
    ws.row_dimensions[start_row + 4].height = 90
    ws.row_dimensions[start_row + 5].height = 150

    # Column widths
    ws.column_dimensions["A"].width = 30
    ws.column_dimensions["B"].width = 25
    ws.column_dimensions["C"].width = 25
    ws.column_dimensions["D"].width = 25



    # ============================
    # TRAINERS COMPLETION RECORD
    # ============================

    trainer_start = start_row + 8

    # Title
    ws.merge_cells(f"A{trainer_start}:E{trainer_start}")

    ws[f"A{trainer_start}"] = "Trainers Completion Record"
    ws[f"A{trainer_start}"].fill = section_fill
    ws[f"A{trainer_start}"].font = Font(size=14, bold=True)
    ws[f"A{trainer_start}"].alignment = Alignment(
        horizontal="center",
        vertical="center"
    )

    for col in ["A","B","C","D","E"]:
        ws[f"{col}{trainer_start}"].border = border

    trainer_header = trainer_start + 1

    headers = [
        "Role",
        "Name",
        "Signature",
        "Date"
    ]

    for col_num, text in enumerate(headers, start=1):

        cell = ws.cell(row=trainer_header, column=col_num)

        cell.value = text
        cell.font = Font(
        name="Calibri",
        size=11,
        bold=True
    )

        cell.alignment = Alignment(
            horizontal="center",
            vertical="center"
        )

        cell.border = border

    trainer_data = trainer_header + 1

    trainer_values = [
        "R&D Head",
        "Mr. Dishant Shah",
        "",
        ""
    ]

    for col_num, value in enumerate(trainer_values, start=1):

        cell = ws.cell(row=trainer_data, column=col_num)

        cell.value = value
        cell.alignment = Alignment(
            horizontal="center",
            vertical="center"
        )

        cell.border = border
        
    # ============================
    # TRAINEE RECORD
    # ============================

    trainee_start = trainer_data + 3

    # Title
    ws.merge_cells(f"A{trainee_start}:E{trainee_start}")

    ws[f"A{trainee_start}"] = "Trainee Record"
    ws[f"A{trainee_start}"].fill = section_fill
    ws[f"A{trainee_start}"].font = Font(size=14, bold=True)
    ws[f"A{trainee_start}"].alignment = Alignment(
        horizontal="center",
        vertical="center"
    )

    for col in ["A","B","C","D","E"]:
        ws[f"{col}{trainee_start}"].border = border

    header_row = trainee_start + 1

    headers = [
        "Trainee Name",
        "Role",
        "Signature",
        "Trainer Initial & Date"
    ]

    for i, text in enumerate(headers, start=1):

        cell = ws.cell(row=header_row, column=i)

        cell.value = text
        cell.font = Font(
        name="Calibri",
        size=11,
        bold=True
    )

        cell.alignment = Alignment(
            horizontal="center",
            vertical="center"
        )

        cell.border = border

    # Create 10 blank rows

    for r in range(header_row + 1, header_row + 11):

        for c in range(1,5):

            cell = ws.cell(row=r, column=c)

            cell.value = ""

            cell.border = border

            cell.alignment = Alignment(
                horizontal="center",
                vertical="center"
            )

        ws.row_dimensions[r].height = 22
    # Save Excel
    filename = f"{topic.strip().replace(' ', '_')}_Training_Record.xlsx"
    save_path = os.path.join(output_folder, filename)

    ws.page_setup.orientation = "landscape"
    ws.page_setup.paperSize = ws.PAPERSIZE_A4

    ws.page_setup.fitToWidth = 1
    ws.page_setup.fitToHeight = 0

    ws.sheet_view.showGridLines = False

    # Hide unused columns
    for col in ["F", "G", "H", "I", "J", "K", "L", "M", "N", "O", "P"]:
        ws.column_dimensions[col].hidden = True

    # Save Excel
    filename = topic.replace(" ", "_") + "_Training_Record.xlsx"
    save_path = os.path.join(output_folder, filename)

    wb.save(save_path)

    print("\nExcel file generated successfully!")
    print(save_path)