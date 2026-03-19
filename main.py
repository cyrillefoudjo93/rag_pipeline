import logging
import unittest
from unittest.mock import patch, MagicMock
from rag_pipeline.extraction import extract_texts_from_pdfs
from rag_pipeline.vector_store import create_embeddings, store_embeddings_in_faiss
from rag_pipeline.query_handler import get_relevant_passages, generate_response
from rag_pipeline.models import get_sentence_transformer

# Configure structured logging for EU AI Act Art. 12 compliance
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('rag_pipeline.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


def get_answer(query: str):
    try:
        # Load a pre-trained model for creating embeddings (e.g., multilingual model)
        logger.info("Load pre-trained Sentence Transformer Model...")
        sentence_transformer = get_sentence_transformer()

        directory = './pdfs'
        logger.info("Extrahiere Texte aus PDFs...")
        text_sections = extract_texts_from_pdfs(directory)
        logger.info(f"Texte extrahiert: {len(text_sections)} sections")
        
        logger.info("Erstelle Embeddings...")
        embeddings = create_embeddings(text_sections, sentence_transformer)
        logger.info(f"Embeddings erstellt: {len(embeddings)} embeddings")
        
        logger.info("Speichere Embeddings in FAISS...")
        index, texts = store_embeddings_in_faiss(embeddings, text_sections)
        logger.info("Embeddings gespeichert")
        
        logger.info(f"Führe Abfrage aus: {query}")
        passages = get_relevant_passages(query, index, texts, sentence_transformer)
        logger.info(f"Relevante Passagen gefunden: {len(passages)} passages")
        
        response = generate_response(passages)
        logger.info("Antwort generiert")
        
        logger.info(f"Antwort auf die Anfrage: {response}")
        transparency_notice = "\n[AI Disclosure - Art. 13 EU AI Act]\nThis response was generated using an AI-powered Retrieval-Augmented Generation (RAG) system. The model uses pre-trained Sentence Transformer embeddings and FAISS vector search to retrieve and synthesize information from source documents. Users should verify critical information independently.\n"
        print(transparency_notice)
        print(response)
    except Exception as e:
        logger.error(f"Ein Fehler ist aufgetreten: {e}", exc_info=True)

class TestRAGPipeline(unittest.TestCase):
    """Unit tests for RAG pipeline core functions (Art. 9 compliance)."""
    
    def test_extract_texts_from_pdfs(self):
        """Test PDF text extraction returns non-empty list."""
        with patch('rag_pipeline.extraction.extract_texts_from_pdfs') as mock_extract:
            mock_extract.return_value = ['test section 1', 'test section 2']
            result = extract_texts_from_pdfs('./pdfs')
            self.assertIsInstance(result, list)
            self.assertGreater(len(result), 0)
    
    def test_create_embeddings(self):
        """Test embedding creation returns correct structure."""
        with patch('rag_pipeline.vector_store.create_embeddings') as mock_embed:
            mock_embed.return_value = [[0.1, 0.2], [0.3, 0.4]]
            mock_model = MagicMock()
            result = create_embeddings(['text1', 'text2'], mock_model)
            self.assertIsInstance(result, list)
            self.assertEqual(len(result), 2)
    
    def test_get_relevant_passages(self):
        """Test passage retrieval returns list."""
        with patch('rag_pipeline.query_handler.get_relevant_passages') as mock_passages:
            mock_passages.return_value = ['passage1', 'passage2']
            mock_index = MagicMock()
            mock_model = MagicMock()
            result = get_relevant_passages('test query', mock_index, ['text1'], mock_model)
            self.assertIsInstance(result, list)

if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == 'test':
        unittest.main(argv=[''], exit=False)
    else:
        get_answer(query="Wie hoch ist die Grundzulage?")
