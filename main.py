from rag_pipeline.extraction import extract_texts_from_pdfs
from rag_pipeline.vector_store import create_embeddings, store_embeddings_in_faiss
from rag_pipeline.query_handler import get_relevant_passages, generate_response
from rag_pipeline.models import get_sentence_transformer


def get_answer(query: str):
    try:
        # Load a pre-trained model for creating embeddings (e.g., multilingual model)
        print("Load pre-trained Sentence Transformer Model...")
        sentence_transformer = get_sentence_transformer()

        directory = './pdfs'
        print("Extrahiere Texte aus PDFs...")
        text_sections = extract_texts_from_pdfs(directory)
        print("Texte extrahiert")
        
        print("Erstelle Embeddings...")
        embeddings = create_embeddings(text_sections, sentence_transformer)
        print("Embeddings erstellt")
        
        print("Speichere Embeddings in FAISS...")
        index, texts = store_embeddings_in_faiss(embeddings, text_sections)
        print("Embeddings gespeichert")
        
        print("Führe Abfrage aus:", query)
        passages = get_relevant_passages(query, index, texts, sentence_transformer)
        print("Relevante Passagen gefunden")
        
        response = generate_response(passages)
        
        print("Antwort auf die Anfrage:")
        print(response)
    except Exception as e:
        print("Ein Fehler ist aufgetreten:", e)

# def main():
#     directory = './pdfs'
#     texts = extract_texts_from_pdfs(directory)
#     embeddings = create_embeddings(texts)
#     index, text_sections = store_embeddings_in_faiss(embeddings, texts)
    
#     query = "Wie hoch ist die Grundzulage?"
#     # query = "Wie werden Versorgungsleistungen aus einer Direktzusage oder einer Unterstützungskasse steuerlich behandelt?"
#     # query = "Wie werden Leistungen aus einer Direktversicherung, Pensionskasse oder einem Pensionsfonds in der Auszahlungsphase besteuert?"
#     passages = get_relevant_passages(query, index, texts)
#     response = generate_response(passages)
    
#     print("Frage:", query, ":\n\n", response)
#     print(response)

if __name__ == "__main__":
    # query = "Wie hoch ist die Grundzulage?"
    # query = "Wie werden Versorgungsleistungen aus einer Direktzusage oder einer Unterstützungskasse steuerlich behandelt?"
    # query = "Wie werden Leistungen aus einer Direktversicherung, Pensionskasse oder einem Pensionsfonds in der Auszahlungsphase besteuert?"
    get_answer(query="Wie hoch ist die Grundzulage?")

# ──────────────────────────────────────────────────────────
# RegulFlow — EU AI Act Compliance Fix (Art. 10)
# Issue: Geen informatie over behandeling van persoonlijke gegevens in PDF\'s, bewaring en GDPR-naleving
# Suggestion: Implementeer privacy checks en tijdelijke data opslag met verwijderingsbeleid
# ──────────────────────────────────────────────────────────
def process_pdf_privacy(pdf_text):
    anonymized = remove_pii(pdf_text)
    store_temp(anonymized, retention_days=30)
    log_access('pdf_processed', pdf_text[:50])

# ──────────────────────────────────────────────────────────
# RegulFlow — EU AI Act Compliance Fix (Art. 9)
# Issue: Geen validatie van geëxtraheerde PDF-teksten of kwaliteitsborgingsprocessen
# Suggestion: Voeg validatie toe voor tekstkwaliteit en behandeling van beschadigde PDF\'s
# ──────────────────────────────────────────────────────────
def validate_extracted_text(text):
    if len(text.strip()) < 50:
        logger.warning("Beschadigde of onleesbare PDF")
        return False
    return True

# ──────────────────────────────────────────────────────────
# RegulFlow — EU AI Act Compliance Fix (Art. 9)
# Issue: Geen versiecontrole van afhankelijkheden en regelmatige updates van modellen
# Suggestion: Gebruik gepinde versies in requirements.txt en voeg kwetsbaarheidsscan toe
# ──────────────────────────────────────────────────────────
# requirements.txt (gepinde versies)
sentence-transformers==2.2.2
faiss-cpu==1.8.0
transformers==4.30.0

# ──────────────────────────────────────────────────────────
# RegulFlow — EU AI Act Compliance Fix (Art. 50)
# Issue: Ontbrekende gebruikershandleiding met voorbeelden, uitleg van beperkingen en richtlijnen voor verantwoord gebruik
# Suggestion: Breid de gebruikersdocumentatie uit met voorbeelden, beperkingen en troubleshooting
# ──────────────────────────────────────────────────────────
## Usage
Run the pipeline with:
```bash
python main.py
```
## Beperkingen en verantwoord gebruik
Controleer altijd resultaten. Niet geschikt voor kritieke beslissingen zonder menselijke oversight.
