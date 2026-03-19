# EU AI Act Compliance: Model Card Documentation

## Overview
This document serves as the official model card for all pre-trained models used in the RAG (Retrieval-Augmented Generation) pipeline, as required by Article 13 of the EU AI Act regarding transparency and documentation of AI systems.

## Model Card: Sentence-Transformers (paraphrase-multilingual-MiniLM-L12-v2)

### Model Identification
- **Model Name**: paraphrase-multilingual-MiniLM-L12-v2
- **Model Type**: Sentence Transformer / Dense Passage Retrieval
- **Version**: Latest from Hugging Face Hub
- **Source**: https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
- **License**: Apache 2.0

### Training Data Characteristics
- **Primary Datasets**: Paraphrase datasets, multilingual corpora
- **Data Sources**: Diverse multilingual text sources including Wikipedia, news articles, and web content
- **Languages Supported**: 50+ languages
- **Training Approach**: Siamese network architecture trained on sentence pairs
- **Data Volume**: Trained on millions of sentence pairs across multiple languages

### Intended Use
- **Primary Purpose**: Generate semantic embeddings for passage retrieval in the RAG pipeline
- **Application Context**: Document retrieval and similarity matching for information extraction
- **Deployment Environment**: Production RAG system for German financial document analysis

### Model Limitations and Known Issues
- **Language Performance Variance**: Performance varies significantly across supported languages; German performance is good but not extensively benchmarked on domain-specific financial terminology
- **Domain Specificity**: May not capture specialized financial or legal terminology without fine-tuning
- **Training Data Bias**: Trained on general web text; may contain societal biases present in source data
- **Multilingual Trade-offs**: Multilingual training may result in lower performance compared to language-specific models
- **Contextual Limitations**: Generates fixed-size embeddings; may lose nuanced contextual information

### Bias Assessment
- **Status**: NOT CONDUCTED
- **Recommendation**: Conduct bias evaluation on domain-specific financial document test sets before production deployment
- **Planned Assessment**: Evaluate for potential biases in retrieval ranking across different document types and financial institutions
- **Mitigation Strategy**: To be implemented post-deployment with continuous monitoring

### Performance Metrics
- **Retrieval Accuracy**: NOT BENCHMARKED
- **Multilingual Performance**: NOT EVALUATED on German financial documents
- **Recommendation**: Establish baseline metrics for retrieval accuracy, precision@k, and NDCG on domain-specific test sets
- **Evaluation Plan**: Benchmark against German financial document corpus before production release

### Data Privacy and Security
- **Training Data Retention**: Model does not retain training data; weights are frozen
- **User Data Processing**: Embeddings are generated locally; no data sent to external services during inference
- **GDPR Compliance**: No personal data is stored or processed by the model itself

---

## Model Card: T5-base (Text-to-Text Transfer Transformer)

### Model Identification
- **Model Name**: t5-base
- **Model Type**: Sequence-to-Sequence Transformer
- **Version**: t5-base from Hugging Face Hub
- **Source**: https://huggingface.co/google-t5/t5-base
- **License**: Apache 2.0

### Training Data Characteristics
- **Primary Dataset**: C4 (Common Crawl)
- **Data Volume**: 750GB of cleaned English text
- **Data Sources**: Common Crawl web pages, filtered and deduplicated
- **Language**: English-dominant; multilingual performance not extensively tested
- **Training Approach**: Multi-task learning with text-to-text framework
- **Preprocessing**: Text normalization, deduplication, and quality filtering applied

### Intended Use
- **Primary Purpose**: Abstractive text summarization and text generation in the RAG pipeline
- **Application Context**: Generating concise summaries of retrieved financial documents
- **Deployment Environment**: Production RAG system for German financial document analysis

### Model Limitations and Known Issues
- **Hallucination Risk**: Model may generate plausible-sounding but factually incorrect information
- **Information Loss**: May omit important details or condense information incorrectly
- **Length Sensitivity**: Performance degrades on very short texts (< 50 tokens) and very long texts (> 1024 tokens)
- **Domain Adaptation**: No fine-tuning for domain-specific financial or legal summarization
- **Language Limitation**: Trained on English-dominant data; German language performance untested
- **Multilingual Capability**: Not designed for multilingual tasks; German text handling is limited
- **Temporal Knowledge**: Training data has knowledge cutoff; may not reflect recent financial regulations or events

### Bias Assessment
- **Status**: NOT CONDUCTED
- **Recommendation**: Conduct bias evaluation on German financial documents to assess:
  - Potential biases in summarization of different financial institutions
  - Language-specific biases when processing German text
  - Fairness in representation of different financial sectors
- **Planned Assessment**: Evaluate summarization quality and potential biases before production deployment
- **Mitigation Strategy**: To be implemented with human review of summaries and continuous monitoring

### Performance Metrics
- **Summarization Quality**: NOT BENCHMARKED
- **ROUGE Scores**: NOT EVALUATED on domain-specific financial documents
- **German Language Performance**: NOT EVALUATED
- **Recommendation**: Establish baseline metrics including ROUGE-1, ROUGE-2, ROUGE-L scores on German financial document test sets
- **Evaluation Plan**: Benchmark against human-written summaries of financial documents before production release

### Data Privacy and Security
- **Training Data Retention**: Model does not retain training data; weights are frozen
- **User Data Processing**: Text processing occurs locally; no data sent to external services during inference
- **GDPR Compliance**: No personal data is stored or processed by the model itself

---

## System-Level Compliance Documentation

### Model Integration and Pipeline Architecture
- **Embedding Model**: Sentence-Transformers generates document and query embeddings
- **Retrieval Component**: Vector similarity search identifies relevant documents
- **Generation Component**: T5-base generates abstractive summaries of retrieved content
- **Pipeline Flow**: Query → Embedding → Retrieval → Summarization → Output

### Risk Assessment
- **High Risk Areas**:
  - Hallucination in T5-base summaries may provide incorrect financial information
  - Multilingual performance gaps for German language processing
  - Domain-specific terminology not captured by general-purpose models
  - Potential biases in document ranking and summarization

- **Mitigation Measures**:
  - Human review of generated summaries before user delivery
  - Confidence scoring and uncertainty quantification
  - Continuous monitoring of output quality
  - Regular bias audits on domain-specific test sets

### Transparency and Explainability
- **Model Decisions**: Retrieval scores and embedding similarity metrics are logged
- **Traceability**: Source documents for retrieved passages are tracked and provided to users
- **Limitations Communication**: Users are informed of model limitations and confidence levels
- **Audit Trail**: All queries and responses are logged for compliance auditing

### Monitoring and Maintenance
- **Performance Monitoring**: Continuous tracking of retrieval accuracy and summarization quality
- **Bias Monitoring**: Regular evaluation for emerging biases in model outputs
- **Update Schedule**: Model versions and performance metrics reviewed quarterly
- **Incident Response**: Process for addressing identified issues or biases

### Compliance Status
- **Article 13 Compliance**: This model card fulfills transparency and documentation requirements
- **Documentation Date**: Generated as part of EU AI Act compliance initiative
- **Review Frequency**: Annual review recommended; more frequent if issues identified
- **Responsible Party**: Development and Operations team

---

## Recommendations for Production Deployment

### Before Deployment
1. Conduct comprehensive bias assessment on German financial documents
2. Establish performance baselines on domain-specific test sets
3. Implement human review process for generated summaries
4. Set up monitoring and logging infrastructure
5. Document all limitations in user-facing documentation

### During Deployment
1. Monitor model performance metrics continuously
2. Track user feedback and error reports
3. Maintain audit logs of all queries and responses
4. Implement confidence scoring for generated content

### Post-Deployment
1. Conduct quarterly bias audits
2. Review and update model cards annually
3. Evaluate fine-tuning opportunities for domain adaptation
4. Assess need for model updates or replacements

---

## Document Control
- **Document Version**: 1.0
- **Last Updated**: 2024
- **Next Review Date**: 2025
- **Compliance Framework**: EU AI Act Article 13
- **Applicable Regulations**: GDPR, EU AI Act
