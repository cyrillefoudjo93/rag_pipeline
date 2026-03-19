
# ──────────────────────────────────────────────────────────
# RegulFlow — EU AI Act Compliance Fix (Buenas Prácticas - Gestión de Datos (Calidad y Gobernanza de Datos de Entrada))
# Issue: El sistema procesa archivos PDF sin validación explícita de calidad de datos ni manejo de errores en extracción de texto.
# Suggestion: Añadir validación de integridad y manejo de errores en la función de extracción de PDFs.
# ──────────────────────────────────────────────────────────
def extract_text_from_pdf(pdf_path):
    if not pdf_path.lower().endswith('.pdf') or not os.path.exists(pdf_path):
        raise ValueError("Archivo PDF inválido")
    text_sections = []
    try:
        with fitz.open(pdf_path) as doc:
            for page in doc:
                text = page.get_text()
                if len(text.strip()) > 50:
                    sections = text.split("\n\n")
                    text_sections.extend(sections)
    except Exception as e:
        print(f"Error extrayendo PDF: {e}")
    return text_sections
