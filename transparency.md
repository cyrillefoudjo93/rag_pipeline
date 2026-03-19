# EU AI Act Compliance: System Card for RAG Pipeline

## System Purpose
This RAG (Retrieval-Augmented Generation) pipeline extracts text from PDF documents, creates vector embeddings, and generates summarized responses to user queries using pre-trained transformer models.

## AI Components & Model Provenance
- **Sentence Embeddings**: sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 (Apache 2.0 License)
- **Summarization Model**: T5-base (Apache 2.0 License, trained on C4 dataset)
- **PDF Extraction**: PyMuPDF (AGPL License)
- **Vector Store**: FAISS (MIT License)

## Capabilities
- Multi-language PDF text extraction from documents in `/pdfs/` directory
- Semantic similarity-based passage retrieval using sentence embeddings
- Abstractive text summarization via T5 model
- Vector-based document indexing and fast similarity search via FAISS
- Query handling with configurable retrieval parameters

## Limitations & Known Issues
- Summarization quality depends on input text coherence and document structure
- No handling of scanned or image-based PDFs (text extraction only)
- Multilingual embedding model may exhibit language-specific performance variations and biases
- No real-time model performance monitoring or drift detection
- Vector embeddings stored in FAISS index without encryption at rest
- Extraction accuracy limited by PDF formatting and encoding issues
- No handling of complex document layouts or tables

## Data Handling
- PDFs are processed in-memory; no persistent storage of raw document content beyond vector embeddings
- Embeddings stored in FAISS index without encryption
- No audit logging of user queries, retrieved passages, or generated summaries
- No data retention policy or automatic cleanup mechanism implemented
- User queries are not logged or persisted

## Intended Use
This system is intended for internal document analysis and information retrieval from trusted PDF sources within the `/pdfs/` directory. It is NOT suitable for:
- Processing sensitive personal data (PII, health records, financial information) without additional safeguards
- Real-time production systems without comprehensive monitoring and error handling
- Automated decision-making affecting individuals or legal determinations
- Processing documents containing confidential or proprietary information without access controls

## Bias & Fairness Considerations
- T5 and sentence-transformers models trained on web data; may reflect societal biases present in training corpora
- Multilingual embedding model performance varies significantly by language; non-English languages may have reduced accuracy
- No bias evaluation, fairness testing, or mitigation strategies have been conducted
- Model outputs may perpetuate stereotypes or demonstrate demographic disparities
- Summarization may inadvertently amplify biases present in source documents

## User Notification & Transparency
When using this system, users must be informed that:
- All responses are AI-generated summaries, not authoritative sources or professional advice
- Accuracy and completeness depend on source document quality and extraction fidelity
- The system may omit, misinterpret, or hallucinate information, particularly for complex or ambiguous content
- Summaries should be verified against original documents before use in decision-making
- The system does not provide legal, medical, or financial advice
- Processing is performed on provided PDF documents; no external data sources are consulted

## Performance & Reliability
- System performance depends on document length, complexity, and language
- No Service Level Agreement (SLA) or uptime guarantees
- No redundancy or failover mechanisms implemented
- Model inference latency varies based on input size and system resources

## Security & Access Control
- No authentication or authorization mechanisms implemented
- No encryption of data in transit or at rest
- No access logging or audit trails
- System assumes trusted execution environment

## Compliance & Governance
- This system card documents compliance with EU AI Act Article 13 (Transparency & Documentation)
- Regular review and updates to this documentation are recommended as the system evolves
- Users should consult legal and compliance teams before deploying in regulated domains
- Model updates or changes to data handling practices require documentation updates

## Recommended Future Improvements
- Implement encryption for stored embeddings and query logs
- Add comprehensive audit logging and user activity tracking
- Conduct formal bias and fairness evaluations
- Implement model performance monitoring and drift detection
- Add access controls and authentication mechanisms
- Develop data retention and deletion policies
- Create user-facing transparency interfaces and explainability features
- Establish incident response and model update procedures
