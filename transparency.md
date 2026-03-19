# Deployment & Operational Readiness (EU AI Act Art. 13, 14)

## System Requirements

### Hardware Specifications
- **Python Version**: 3.8 or higher
- **RAM**: Minimum 8GB (16GB recommended for large PDF collections)
- **Disk Space**: 5GB for models + additional space for PDF storage
- **GPU**: Optional (CUDA 11.8+ for acceleration)
- **Operating System**: Linux, macOS, or Windows

### Software Dependencies
- Git for version control
- Python virtual environment support
- pip package manager

## Installation Instructions

### Step 1: Clone Repository
```bash
git clone https://github.com/cyrillefoudjo93/rag_pipeline.git
cd rag_pipeline
```

### Step 2: Create Virtual Environment
```bash
python -m venv venv
```

### Step 3: Activate Virtual Environment
**Linux/macOS:**
```bash
source venv/bin/activate
```

**Windows:**
```bash
venv\Scripts\activate
```

### Step 4: Install Dependencies
```bash
pip install -r requirements.txt
```

## Configuration Management

### Environment Variables
Create a `.env` file in the project root directory:
```
PDF_DIRECTORY=./pdfs
MODEL_NAME=sentence-transformers/all-MiniLM-L6-v2
LOG_LEVEL=INFO
VECTOR_STORE_PATH=./vector_store
```

### Configuration Files

#### PDF Directory Configuration
- **Location**: `rag_pipeline/extraction.py`
- **Default**: `./pdfs`
- **Override**: Set `PDF_DIRECTORY` environment variable

#### Model Selection
- **Location**: `rag_pipeline/models.py`
- **Function**: `get_sentence_transformer()`
- **Default Model**: sentence-transformers/all-MiniLM-L6-v2
- **Configuration**: Modify model name in environment variable `MODEL_NAME`

#### Logging Configuration
- **Location**: `rag_pipeline/logging_config.py`
- **Log Level**: Set via `LOG_LEVEL` environment variable (DEBUG, INFO, WARNING, ERROR, CRITICAL)
- **Log Output**: Console and file-based logging

#### Vector Store Configuration
- **Location**: `rag_pipeline/vector_store.py`
- **Storage Path**: Set via `VECTOR_STORE_PATH` environment variable
- **Default**: `./vector_store`

## Running the System

### Development Mode
```bash
python main.py
```

### With Custom Configuration
```bash
export PDF_DIRECTORY=/path/to/pdfs
export MODEL_NAME=sentence-transformers/all-mpnet-base-v2
export LOG_LEVEL=DEBUG
python main.py
```

## Production Deployment

### Environment Configuration
- Use environment variables for all configuration parameters
- Never hardcode sensitive information or paths
- Implement configuration validation on startup
- Document all required environment variables

### API Service Deployment
- Implement REST API wrapper using Flask or FastAPI
- Configure CORS for cross-origin requests
- Implement request validation and error handling
- Set up API rate limiting and throttling

### Monitoring and Observability
- Configure application logging with centralized log aggregation
- Implement health check endpoints
- Set up performance metrics collection
- Configure alerting for errors and anomalies
- Monitor resource utilization (CPU, memory, disk)

### Security and Access Control
- Implement authentication (API keys, OAuth2, or JWT)
- Configure authorization for different user roles
- Enable HTTPS/TLS for all communications
- Implement audit logging for all operations
- Set up firewall rules and network segmentation

### Deployment Checklist
- [ ] All environment variables configured
- [ ] Database/vector store initialized
- [ ] SSL certificates installed
- [ ] Monitoring and alerting configured
- [ ] Backup and recovery procedures tested
- [ ] Access controls and authentication enabled
- [ ] Log aggregation configured
- [ ] Performance baselines established
- [ ] Disaster recovery plan documented
- [ ] Security audit completed

## Operational Procedures

### Startup Procedure
1. Verify all environment variables are set
2. Validate configuration files
3. Check disk space availability
4. Initialize vector store if needed
5. Start application service
6. Verify health check endpoint

### Shutdown Procedure
1. Gracefully stop accepting new requests
2. Wait for in-flight requests to complete
3. Flush logs and close file handles
4. Stop application service
5. Verify clean shutdown in logs

### Troubleshooting
- Check logs in `./logs` directory
- Verify environment variables are correctly set
- Ensure PDF directory exists and is readable
- Confirm sufficient disk space available
- Validate model files are downloaded and accessible

## Compliance Documentation

This deployment documentation fulfills EU AI Act Article 13 and Article 14 requirements by providing:
- Complete system requirements and specifications
- Detailed installation and configuration instructions
- Environment management procedures
- Production deployment guidelines
- Operational procedures and monitoring requirements
- Security and access control specifications
