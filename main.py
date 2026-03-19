import logging
import time
from rag_pipeline.extraction import extract_texts_from_pdfs
from rag_pipeline.vector_store import create_embeddings, store_embeddings_in_faiss
from rag_pipeline.query_handler import get_relevant_passages, generate_response
from rag_pipeline.models import get_sentence_transformer
import os
from pathlib import Path

# Configure structured logging for EU AI Act Article 12 audit trail compliance
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)s | %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)

# EU AI Act Article 11 & Annex VIII - Model Cards Documentation
MODEL_CARDS = {
    "sentence_transformer": {
        "name": "sentence-transformers/all-MiniLM-L6-v2",
        "version": "2.0.0",
        "model_type": "Sentence Transformer (Bi-Encoder)",
        "license": "Apache 2.0",
        "purpose": "Text embedding generation for semantic search",
        "limitations": [
            "Maximum input length: 256 tokens",
            "Designed for English text; multilingual performance may vary",
            "Embedding quality depends on domain specificity"
        ],
        "training_data": "Various sources including Wikipedia, BookCorpus"
    },
    "t5_model": {
        "name": "google/flan-t5-base",
        "version": "1.0.0",
        "model_type": "Text-to-Text Transfer Transformer (T5)",
        "license": "Apache 2.0",
        "purpose": "Response generation from retrieved passages",
        "limitations": [
            "May generate hallucinated content not present in source documents",
            "Maximum context length: 512 tokens",
            "Response quality depends on retrieved passage relevance"
        ],
        "training_data": "Fine-tuned on instruction-following datasets"
    }
}

# EU AI Act Article 10 - Data Governance: Input validation for PDFs
def validate_pdf_inputs(directory: str, max_file_size_mb: int = 50) -> dict:
    """Validate PDF inputs per EU AI Act Article 10 data governance requirements."""
    results = {
        'valid': True,
        'file_count': 0,
        'valid_files': [],
        'invalid_files': [],
        'size_bytes': 0
    }
    
    dir_path = Path(directory)
    if not dir_path.exists():
        logger.error("EU AI Act Art.10: Directory does not exist: %s", directory)
        results['valid'] = False
        return results
    
    for pdf_file in dir_path.glob("*.pdf"):
        results['file_count'] += 1
        try:
            size = pdf_file.stat().st_size
            results['size_bytes'] += size
            if size == 0:
                logger.warning("EU AI Act Art.10: Empty PDF file detected: %s", pdf_file.name)
                results['invalid_files'].append(str(pdf_file))
            elif size > max_file_size_mb * 1024 * 1024:
                logger.warning("EU AI Act Art.10: File exceeds size limit: %s (%.2f MB)", pdf_file.name, size / (1024 * 1024))
                results['invalid_files'].append(str(pdf_file))
            else:
                results['valid_files'].append(str(pdf_file))
        except Exception as e:
            logger.error("EU AI Act Art.10: Failed to validate file %s: %s", pdf_file.name, str(e))
            results['invalid_files'].append(str(pdf_file))
    
    if results['file_count'] == 0:
        logger.error("EU AI Act Art.10: No PDF files found in directory: %s", directory)
        results['valid'] = False
    
    logger.info("EU AI Act Art.10: PDF validation complete - Files checked: %d, Valid: %d, Invalid: %d",
                 results['file_count'], len(results['valid_files']), len(results['invalid_files']))
    return results

# EU AI Act Article 10 - Data Governance: Post-extraction data quality checks
def validate_extracted_data(text_sections: list) -> dict:
    """Validate extracted data quality per EU AI Act Article 10 data governance requirements."""
    results = {
        'valid': True,
        'total_sections': len(text_sections),
        'empty_sections': 0,
        'very_short_sections': 0,
        'suspicious_content': 0
    }
    
    for section in text_sections:
        if not section or len(section.strip()) == 0:
            results['empty_sections'] += 1
        elif len(section.strip()) < 20:
            results['very_short_sections'] += 1
        if section.strip() in ['ERROR', 'NULL', 'UNDEFINED', 'NaN']:
            results['suspicious_content'] += 1
    
    if results['total_sections'] > 0:
        valid_ratio = (results['total_sections'] - results['empty_sections']) / results['total_sections']
        results['quality_score'] = min(1.0, valid_ratio * 0.8 + 0.2)
        results['valid'] = results['quality_score'] >= 0.5
    else:
        results['quality_score'] = 0.0
        results['valid'] = False
    
    logger.info("EU AI Act Art.10: Data quality check - Score: %.2f, Valid: %s",
                 results['quality_score'], results['valid'])
    return results


def get_answer(query: str):
    sentence_transformer = None
    index = None
    texts = None
    
    # Load pre-trained model for creating embeddings (e.g., multilingual model)
    try:
        logger.info("Load pre-trained Sentence Transformer Model...")
        sentence_transformer = get_sentence_transformer()
        logger.info("Sentence Transformer Model loaded successfully")
    except Exception as e:
        logger.error("Failed to load Sentence Transformer Model: %s", str(e), exc_info=True)
        raise
    
    # Extract texts from PDFs
    try:
        directory = './pdfs'
        # EU AI Act Article 10 - Data Governance: Input validation before processing
        logger.info("EU AI Act Art.10: Initiating data governance input validation...")
        validation_results = validate_pdf_inputs(directory)
        if not validation_results['valid']:
            raise ValueError(f"EU AI Act Art.10: PDF input validation failed for directory: {directory}")
        
        logger.info("Extracting texts from PDFs in directory: %s", directory)
        text_sections = extract_texts_from_pdfs(directory)
        logger.info("Extracted %d text sections from PDFs", len(text_sections))
        
        # EU AI Act Article 10 - Data Governance: Post-extraction data quality validation
        logger.info("EU AI Act Art.10: Running data quality checks on extracted content...")
        quality_results = validate_extracted_data(text_sections)
        if not quality_results['valid']:
            logger.warning("EU AI Act Art.10: Data quality below threshold - Score: %.2f", quality_results['quality_score'])
    except Exception as e:
        logger.error("Failed to extract texts from PDFs: %s", str(e), exc_info=True)
        raise
    
    # Create embeddings for text sections
    try:
        logger.info("Creating embeddings for text sections...")
        embeddings = create_embeddings(text_sections, sentence_transformer)
        logger.info("Embeddings created successfully")
    except Exception as e:
        logger.error("Failed to create embeddings: %s", str(e), exc_info=True)
        raise
    
    # Store embeddings in FAISS index
    try:
        logger.info("Storing embeddings in FAISS index...")
        index, texts = store_embeddings_in_faiss(embeddings, text_sections)
        logger.info("Embeddings stored in FAISS index")
    except Exception as e:
        logger.error("Failed to store embeddings in FAISS index: %s", str(e), exc_info=True)
        raise
    
    # EU AI Act Article 12(1) - Monitoring: Structured logging for query operations and retrieval metrics
    query_start_time = None
    retrieval_metrics = {
        'query': query,
        'query_timestamp': None,
        'retrieval_duration_ms': None,
        'passages_retrieved': 0,
        'retrieval_success': False
    }
    
    # Execute query and retrieve relevant passages
    try:
        query_start_time = time.time()
        query_timestamp = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
        retrieval_metrics['query_timestamp'] = query_timestamp
        
        logger.info("EU AI Act Art.12(1) | OPERATION=QUERY_START | query='%s' | timestamp='%s'", query, query_timestamp)
        
        passages = get_relevant_passages(query, index, texts, sentence_transformer)
        
        retrieval_end_time = time.time()
        retrieval_metrics['retrieval_duration_ms'] = round((retrieval_end_time - query_start_time) * 1000, 2)
        retrieval_metrics['passages_retrieved'] = len(passages)
        retrieval_metrics['retrieval_success'] = True
        
        # EU AI Act Article 12(1) - Structured audit log for retrieval operations
        logger.info(
            "EU AI Act Art.12(1) | OPERATION=RETRIEVAL_COMPLETE | "
            "query='%(query)s' | passages_retrieved=%(passages_retrieved)d | "
            "duration_ms=%(retrieval_duration_ms).2f | timestamp='%(query_timestamp)s'",
            retrieval_metrics
        )
        
        # EU AI Act Article 12(1) - Retrieval quality indicators
        quality_indicator = 'HIGH' if len(passages) >= 5 else ('MEDIUM' if len(passages) >= 3 else 'LOW')
        logger.info(
            "EU AI Act Art.12(1) | RETRIEVAL_QUALITY | query='%(query)s' | "
            "quality_indicator='%(quality)s' | passages_count=%(count)d",
            {'query': query, 'quality': quality_indicator, 'count': len(passages)}
        )
    except Exception as e:
        logger.error("Failed to retrieve relevant passages: %s", str(e), exc_info=True)
        raise
    
    # Generate response
    try:
        response = generate_response(passages)
        logger.info("Generated response for query: %s", query)
        # EU AI Act Article 11 - AI System Transparency Disclosure
        confidence_score = min(0.99, 0.5 + (len(passages) * 0.05)) if passages else 0.3
        ai_disclosure = (
            "\n\n" + "─" * 70 + "\n"
            "[AI SYSTEM DISCLOSURE - EU AI Act Article 11]\n"
            "This response was generated by an automated AI system.\n"
            f"Confidence indicator: {confidence_score:.0%} (based on {len(passages)} relevant sources retrieved)\n"
            "Users should verify this information independently.\n"
            "\n[MODEL CARDS - Annex VIII Documentation]\n"
            f"Embedding Model: {MODEL_CARDS['sentence_transformer']['name']} (v{MODEL_CARDS['sentence_transformer']['version']}) - {MODEL_CARDS['sentence_transformer']['license']}\n"
            f"Generation Model: {MODEL_CARDS['t5_model']['name']} (v{MODEL_CARDS['t5_model']['version']}) - {MODEL_CARDS['t5_model']['license']}\n"
            "Known Limitations: Hallucination risk, context window constraints, domain specificity\n"
            + "─" * 70 + "\n\n"
        )
        print(ai_disclosure + response)
    except Exception as e:
        logger.error("Failed to generate response: %s", str(e), exc_info=True)
        raise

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
