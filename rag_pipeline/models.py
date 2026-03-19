from transformers import T5ForConditionalGeneration, T5Tokenizer
from sentence_transformers import SentenceTransformer
import logging
import re

# Singleton pattern for T5 model and tokenizer
_t5_model = None
_t5_tokenizer = None
_sentence_transformer = None

def get_t5_model():
    global _t5_model
    if _t5_model is None:
        try:
            _t5_model = T5ForConditionalGeneration.from_pretrained('t5-base')
        except Exception as e:
            logging.error(f"Error loading T5 model: {str(e)}")
            raise
    return _t5_model

def get_t5_tokenizer():
    global _t5_tokenizer
    if _t5_tokenizer is None:
        try:
            _t5_tokenizer = T5Tokenizer.from_pretrained('t5-base', legacy=False)
        except Exception as e:
            logging.error(f"Error loading T5 tokenizer: {str(e)}")
            raise
    return _t5_tokenizer

# Singleton pattern for Sentence Transformer model
def get_sentence_transformer():
    global _sentence_transformer
    if _sentence_transformer is None:
        try:
            _sentence_transformer = SentenceTransformer('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2')
        except Exception as e:
            logging.error(f"Error loading Sentence Transformer model: {str(e)}")
            raise
    return _sentence_transformer



# GDPR/RGPD Compliance: Basic function for handling personal data in extracted text
def anonymize_text(text):
    """Basic anonymization for potential personal data.
    Logs warning and redacts common PII. Use on PDF extracted text."""
    logging.warning("Applying basic anonymization for potential personal data (GDPR compliance).")
    if not isinstance(text, str):
        return text
    # Basic PII redaction
    text = re.sub(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b', '[EMAIL]', text)
    text = re.sub(r'\b(?:\+?\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b', '[PHONE]', text)
    return text
