import logging
from rag_pipeline.extraction import extract_texts_from_pdfs
from rag_pipeline.vector_store import create_embeddings, store_embeddings_in_faiss
from rag_pipeline.query_handler import get_relevant_passages, generate_response
from rag_pipeline.models import get_sentence_transformer

# EU AI Act compliance: Validation function for summary results (Testabilité et validation)
def validate_summary_result(query: str, passages: list, response: str) -> dict:
    """
    Validate the quality and validity of a generated summary/response.
    
    Returns a dict with validation status and details for EU AI Act compliance.
    """
    validation_result = {
        "is_valid": True,
        "checks": {}
    }
    
    # Check 1: Response is not empty
    validation_result["checks"]["response_not_empty"] = bool(response and response.strip())
    if not validation_result["checks"]["response_not_empty"]:
        validation_result["is_valid"] = False
    
    # Check 2: Response has minimum length (meaningful content)
    validation_result["checks"]["minimum_length"] = len(response.strip()) >= 10 if response else False
    if not validation_result["checks"]["minimum_length"]:
        validation_result["is_valid"] = False
    
    # Check 3: Relevant passages were found
    validation_result["checks"]["passages_found"] = len(passages) > 0 if passages else False
    if not validation_result["checks"]["passages_found"]:
        validation_result["is_valid"] = False
    
    # Check 4: Query was provided
    validation_result["checks"]["query_provided"] = bool(query and query.strip())
    if not validation_result["checks"]["query_provided"]:
        validation_result["is_valid"] = False
    
    logger.info("EU AI Act validation: Result validation completed - Valid: %s", validation_result["is_valid"])
    return validation_result

# Configure structured logging for EU AI Act compliance (Monitoring et maintenance)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)


def get_answer(query: str):
    try:
        logger.info("EU AI Act monitoring: Pipeline execution started")
        # Load a pre-trained model for creating embeddings (e.g., multilingual model)
        logger.info("Load pre-trained Sentence Transformer Model...")
        sentence_transformer = get_sentence_transformer()

        directory = './pdfs'
        logger.info("Extrahiere Texte aus PDFs...")
        text_sections = extract_texts_from_pdfs(directory)
        logger.info("Texte extrahiert: %d Abschnitte gefunden", len(text_sections))
        
        logger.info("Erstelle Embeddings...")
        embeddings = create_embeddings(text_sections, sentence_transformer)
        logger.info("Embeddings erstellt: %d Vektoren", len(embeddings))
        
        logger.info("Speichere Embeddings in FAISS...")
        index, texts = store_embeddings_in_faiss(embeddings, text_sections)
        logger.info("Embeddings gespeichert: Index erstellt")
        
        logger.info("Führe Abfrage aus: %s", query)
        passages = get_relevant_passages(query, index, texts, sentence_transformer)
        logger.info("Relevante Passagen gefunden: %d Passagen", len(passages))
        
        response = generate_response(passages)
        
        # EU AI Act compliance: Validate summary result (Testabilité et validation)
        validation_result = validate_summary_result(query, passages, response)
        if not validation_result["is_valid"]:
            logger.warning("EU AI Act validation: Summary result validation failed - %s", validation_result["checks"])
        
        logger.info("EU AI Act monitoring: Pipeline execution completed")
        
        # EU AI Act Art. 50 - Disclosure requirement for AI-generated content (Accessibilité et usabilité)
        ai_disclosure = "[Dieser Inhalt wurde KI-generiert. Die Antworten können Fehler enthalten und sollten vor der Verwendung überprüft werden. Dies ist keine professionelle Beratung.]"
        
        logger.info("Antwort generiert mit KI-Disclosure")
        print(ai_disclosure, response)
    except Exception as e:
        logger.error("Ein Fehler ist aufgetreten: %s", str(e), exc_info=True)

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
    # EU AI Act compliance: Basic unit tests for validation function (Testabilité et validation)
    
    def test_validate_summary_result():
        """Unit tests for validate_summary_result function."""
        
        # Test 1: Valid input
        result = validate_summary_result(
            query="Test query?",
            passages=["relevant passage 1", "relevant passage 2"],
            response="This is a valid response with sufficient length."
        )
        assert result["is_valid"] == True, "Valid input should pass validation"
        
        # Test 2: Empty response
        result = validate_summary_result(
            query="Test query?",
            passages=["relevant passage"],
            response=""
        )
        assert result["is_valid"] == False, "Empty response should fail validation"
        assert result["checks"]["response_not_empty"] == False
        
        # Test 3: Response too short
        result = validate_summary_result(
            query="Test query?",
            passages=["relevant passage"],
            response="Hi"
        )
        assert result["is_valid"] == False, "Short response should fail validation"
        assert result["checks"]["minimum_length"] == False
        
        # Test 4: No passages found
        result = validate_summary_result(
            query="Test query?",
            passages=[],
            response="Some response text here"
        )
        assert result["is_valid"] == False, "No passages should fail validation"
        assert result["checks"]["passages_found"] == False
        
        # Test 5: No query provided
        result = validate_summary_result(
            query="",
            passages=["relevant passage"],
            response="Some response text here"
        )
        assert result["is_valid"] == False, "No query should fail validation"
        assert result["checks"]["query_provided"] == False
        
        logger.info("EU AI Act validation: All unit tests passed")
        print("All unit tests passed!")
    
    # Run unit tests
    test_validate_summary_result()
    
    # query = "Wie hoch ist die Grundzulage?"
    # query = "Wie werden Versorgungsleistungen aus einer Direktzusage oder einer Unterstützungskasse steuerlich behandelt?"
    # query = "Wie werden Leistungen aus einer Direktversicherung, Pensionskasse oder einem Pensionsfonds in der Auszahlungsphase besteuert?"
    get_answer(query="Wie hoch ist die Grundzulage?")
