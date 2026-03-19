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

## Technical Documentation

### Architecture
The system follows a standard RAG architecture:
1. **Document Processing**: PDFs are parsed using PyMuPDF to extract raw text.
2. **Chunking**: Text is split into smaller segments for better retrieval granularity.
3. **Embedding**: Text chunks are converted to vectors using a sentence-transformers model.
4. **Indexing**: Vectors are stored in a FAISS index for fast similarity search.
5. **Retrieval**: For a given query, the system retrieves the most relevant chunks.
6. **Generation**: Retrieved context is fed to an LLM (via transformers) along with the query to generate an informed response.

### Models Used
- **Embedding Model**: Sentence-Transformers (e.g. all-MiniLM-L6-v2 or similar multilingual model)
- **LLM**: Hugging Face Transformers library with a causal language model for response generation
- **Vector Store**: FAISS (CPU version)

### Design Decisions
- Chose local open-source tools to ensure data privacy and offline capability
- Used FAISS for its speed and low resource requirements compared to more complex vector DBs
- Relied on sentence-transformers for high-quality embeddings without needing to train custom models
- Kept implementation simple for educational and prototyping purposes

### Limitations
- Only supports PDF files
- Basic text extraction without advanced layout analysis
- PDF extraction quality depends on input document quality (scanned, low-resolution or complex PDFs may result in inaccurate text)
- Potential biases in the embedding models and LLM outputs inherited from training data
- No advanced features like hybrid search or reranking implemented
- Performance depends heavily on hardware (CPU-based by default)
- No persistent storage beyond basic FAISS index saving
- Limited error handling and production readiness features