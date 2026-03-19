# RAG Pipeline

This Python package implements a Retrieval-Augmented Generation (RAG) pipeline for extracting text from PDFs, storing it in a vector database, and querying for relevant information.

## Installation

Clone the repository and install the package:

```bash
git clone https://github.com/cyrillefoudjo93/rag_pipeline.git
cd rag_pipeline
pip install -e .
```

Install the necessary packages using:

```bash
pip install -r requirements.txt
```

## Usage
Run the pipeline with:
```bash
python main.py
```
If it dosen't work, try to run following script (it contains all necessary functions used on the RAG Pipeline) from the dev directory:
```bash
cd dev
python tryIt.py
``` 

## Dependecies
- PyMuPDF
- sentence-transformers
- faiss-cpu
- transformers
- torch
- numpy
- sentencepiece
- protobuf

## Architecture

This RAG pipeline follows a three-stage architecture:

1. **Document Ingestion**: PDFs are loaded and text is extracted using PyMuPDF (fitz).
2. **Vector Storage**: Text is chunked and converted to embeddings using sentence-transformers, then stored in FAISS for efficient similarity search.
3. **Query Processing**: User queries are embedded and compared against the vector database to retrieve the most relevant document chunks.

### Components
- `main.py`: Entry point for running the full pipeline
- `dev/tryIt.py`: Development script for testing individual functions
- Core modules handle text extraction, embedding generation, and retrieval logic

## Models

- **Embedding Model**: `sentence-transformers/all-MiniLM-L6-v2` - a lightweight, efficient model for generating sentence embeddings
- **Vector Database**: FAISS (Facebook AI Similarity Search) for fast approximate nearest neighbor search
- **PDF Processing**: PyMuPDF for robust text extraction from PDF documents

## Design Decisions

- **Chunking Strategy**: Fixed-size text chunking with overlap to preserve context across boundaries
- **Retrieval Method**: Cosine similarity search using FAISS index for relevant document retrieval
- **Modularity**: Separate functions for extraction, embedding, and retrieval to allow independent testing and modification
- **No External API Dependencies**: All processing runs locally for data privacy and control

## GDPR Compliance (RGPD)

This RAG pipeline processes documents that may contain personal data. It is the user's responsibility to ensure compliance with the General Data Protection Regulation (GDPR / RGPD).

### Data Handling Recommendations

- **Data Minimization**: Only process documents that are necessary for your use case.
- **Storage**: Vector embeddings are stored in FAISS. Ensure the database is secured and access-controlled.
- **Retention**: Implement data retention policies and delete embeddings when no longer needed.
- **Consent**: Ensure you have proper legal basis for processing any personal data contained in documents.
- **Security**: Run the pipeline in a secure environment and encrypt sensitive data at rest.

For questions about data protection, consult your Data Protection Officer (DPO).