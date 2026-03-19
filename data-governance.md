# Data Governance Policy

## Overview
This document establishes the data governance framework for the RAG (Retrieval-Augmented Generation) pipeline system in compliance with EU AI Act Article 10 (Data Governance & Input Validation) and GDPR requirements.

## 1. Data Sources

### Input Data
- **Source Type**: PDF documents provided by authorized users
- **Location**: `pdfs/` directory containing German Federal Ministry of Finance (BMF) documents
- **Format**: PDF files (e.g., BMF_2013_07_24.pdf, BMF_2017_12_06.pdf, BMF_2017_12_21.pdf, BMF_2021_08_12.pdf, BMF_2023_10_05.pdf)
- **Access Method**: File system access via `rag_pipeline/extraction.py`
- **Data Classification**: Official government documents (low sensitivity for this dataset)

### Processing Pipeline
- **Extraction**: Text extracted from PDFs in `rag_pipeline/extraction.py`
- **Processing**: Text processing and embedding generation in `rag_pipeline/models.py`
- **Storage**: Vector embeddings stored in FAISS index via `rag_pipeline/vector_store.py`
- **Query Handling**: Query processing and retrieval in `rag_pipeline/query_handler.py`

### Output Data
- **Format**: Summarized text responses returned to user
- **Delivery**: Console output via `main.py` and `dev/tryIt.py`
- **Persistence**: No persistent storage of outputs

## 2. Data Retention Policy

### Raw PDF Documents
- **Retention**: Not persisted after processing
- **Processing Method**: Loaded into memory, processed, and discarded
- **Lifecycle**: Exists only during active session
- **Cleanup**: Automatic upon process termination

### Extracted Text Data
- **Retention Duration**: Session-based only
- **Storage Location**: In-memory during processing
- **Lifecycle**: Cleared when application exits
- **Access Pattern**: Read-only during session

### Vector Embeddings
- **Retention Duration**: Session-based only
- **Storage Location**: FAISS index in memory
- **Lifecycle**: Cleared on application termination
- **Persistence**: No disk persistence implemented

### Query Logs
- **Current Status**: NOT CURRENTLY LOGGED
- **Recommendation**: Implement structured logging in future versions
- **Proposed Location**: Separate audit log file (to be implemented)

### Session Data
- **Retention Period**: Duration of application execution only
- **Automatic Cleanup**: All data cleared on process exit
- **No Backup**: No backup or archival of session data

## 3. Sensitive Data Handling

### Current Risk Assessment

#### Identified Risks
1. **Personal Data Exposure**: PDFs may contain personal identifiers (names, addresses, financial information)
2. **Unencrypted Storage**: Embeddings stored in plaintext FAISS index
3. **No Access Controls**: No authentication or authorization mechanisms
4. **No Audit Trail**: Data access not logged or monitored
5. **No Data Minimization**: All extracted text retained in memory

#### Data Categories at Risk
- Personal names and identifiers
- Financial information
- Government document metadata
- Query content and user interactions

### Safeguards Status

#### Currently Implemented
- Session-based data isolation (no persistent storage)
- In-memory processing only
- Automatic data cleanup on exit

#### NOT IMPLEMENTED (Required for Production)
- Encryption of embeddings
- User authentication and authorization
- Access logging and audit trails
- Data classification mechanisms
- Encryption at rest and in transit

### Recommended Safeguards (Priority Order)

#### Priority 1: Immediate Implementation
1. **Data Classification**: Implement classification system for input PDFs
   - Mark documents with sensitivity levels
   - Restrict processing of highly sensitive documents
   - Document classification rationale

2. **Access Logging**: Implement comprehensive audit trail
   - Log all data access events
   - Record user identity, timestamp, and action
   - Store logs securely with retention policy

3. **User Authentication**: Implement basic authentication
   - Require user identification before access
   - Maintain user session records
   - Implement role-based access control

#### Priority 2: Short-term Implementation
4. **Encryption**: Implement encryption for sensitive data
   - Encrypt embeddings in FAISS index
   - Use encryption for inter-process communication
   - Implement key management system

5. **Data Minimization**: Reduce data retention
   - Process only necessary text segments
   - Implement query-specific data retention
   - Clear intermediate processing data

#### Priority 3: Long-term Implementation
6. **Secure Deletion**: Implement cryptographic erasure
   - Overwrite sensitive data before deallocation
   - Implement secure file deletion for logs
   - Verify deletion completion

## 4. Data Subject Rights (GDPR Compliance)

### Right to Access (Article 15)
- **Current Status**: NOT IMPLEMENTED
- **Required Mechanism**: Data access API endpoint
- **Implementation**: Create endpoint in `rag_pipeline/query_handler.py`
- **Scope**: Allow users to retrieve all processed data associated with their session
- **Timeline**: To be implemented in next release

### Right to Deletion (Article 17)
- **Current Status**: PARTIALLY IMPLEMENTED (automatic on exit)
- **Required Mechanism**: On-demand deletion API
- **Implementation**: Add deletion function to `rag_pipeline/vector_store.py`
- **Scope**: Delete specific embeddings, logs, and session data
- **Timeline**: To be implemented in next release

### Right to Portability (Article 20)
- **Current Status**: NOT IMPLEMENTED
- **Required Mechanism**: Data export API
- **Implementation**: Create export function in `rag_pipeline/query_handler.py`
- **Format**: JSON or CSV export of processed data
- **Scope**: Export all user-associated data in machine-readable format
- **Timeline**: To be implemented in next release

### Right to Rectification (Article 16)
- **Current Status**: NOT APPLICABLE (read-only processing)
- **Rationale**: System processes documents without modification
- **Note**: Users must correct source documents before reprocessing

### Right to Object (Article 21)
- **Current Status**: NOT IMPLEMENTED
- **Required Mechanism**: Processing opt-out mechanism
- **Implementation**: Add user preference system
- **Timeline**: To be implemented in next release

## 5. Data Processing Activities

### Processing Purpose
- Extract and analyze text from PDF documents
- Generate vector embeddings for semantic search
- Provide query-based information retrieval
- Support research and analysis workflows

### Legal Basis
- User consent (explicit acceptance required)
- Legitimate interest (document analysis and research)
- Compliance with legal obligations (audit trail maintenance)

### Data Processing Locations
- `rag_pipeline/extraction.py`: PDF text extraction
- `rag_pipeline/models.py`: Embedding generation
- `rag_pipeline/vector_store.py`: Vector storage and retrieval
- `rag_pipeline/query_handler.py`: Query processing
- `main.py`: User interface and orchestration

### Data Processors
- System administrators (access to source code and configuration)
- End users (access to query interface only)

### Data Retention Schedule
| Data Type | Retention Period | Deletion Method |
|-----------|------------------|-----------------|
| Raw PDFs | Session only | Automatic on exit |
| Extracted Text | Session only | Automatic on exit |
| Embeddings | Session only | Automatic on exit |
| Query Logs | NOT LOGGED | N/A |
| Session Records | Session only | Automatic on exit |

## 6. Data Protection Impact Assessment (DPIA)

### Risk Level: MEDIUM (Current Implementation)

#### High-Risk Areas
- Unencrypted in-memory storage of extracted text
- No access controls or authentication
- No audit trail of data processing
- Potential exposure of sensitive government document content

#### Mitigation Measures
- Implement encryption for all sensitive data
- Add user authentication and authorization
- Establish comprehensive audit logging
- Implement data classification system
- Document all processing activities

### Risk Level: LOW (Recommended Implementation)
After implementing Priority 1 and 2 safeguards above.

## 7. Third-Party Data Sharing

### Current Policy
- **No Third-Party Sharing**: Data is not shared with external services
- **No Cloud Storage**: All processing occurs locally
- **No Analytics**: No usage analytics or telemetry collection
- **No Subprocessors**: No external data processors

### Future Considerations
- If cloud deployment is planned, establish Data Processing Agreements (DPA)
- Document all subprocessors and their data handling practices
- Implement data residency requirements for EU compliance

## 8. Data Breach Response Plan

### Incident Response Procedure
1. **Detection**: Monitor for unauthorized access or data exposure
2. **Containment**: Immediately terminate affected sessions
3. **Assessment**: Evaluate scope and impact of breach
4. **Notification**: Inform affected data subjects within 72 hours (GDPR requirement)
5. **Documentation**: Record all breach details and remediation steps
6. **Prevention**: Implement measures to prevent recurrence

### Contact Information (To be established)
- Data Protection Officer: [To be assigned]
- Security Team: [To be assigned]
- Incident Response: [To be assigned]

## 9. Compliance Checklist

### EU AI Act Article 10 Compliance
- [ ] Data governance documentation established (this document)
- [ ] Data sources documented
- [ ] Data retention policies defined
- [ ] Sensitive data handling procedures documented
- [ ] Data quality measures implemented
- [ ] Input validation mechanisms implemented
- [ ] Data access controls established
- [ ] Audit trail implementation completed

### GDPR Compliance
- [ ] Data subject rights mechanisms implemented
- [ ] Data Processing Agreement established
- [ ] Privacy policy published
- [ ] Consent management system implemented
- [ ] Data breach notification procedure established
- [ ] Data Protection Impact Assessment completed
- [ ] Legitimate interest assessment documented

### Implementation Status
- **Completed**: Data governance documentation, data source identification, retention policy definition
- **In Progress**: Sensitive data handling procedures
- **To Be Implemented**: Access controls, audit trails, data subject rights mechanisms, encryption

## 10. Review and Update Schedule

### Review Frequency
- **Quarterly**: Review data handling practices and incidents
- **Annually**: Comprehensive policy review and update
- **As Needed**: Update upon regulatory changes or system modifications

### Last Updated
- Initial version: [Current Date]
- Next Review: [Quarterly]

### Approval
- Data Protection Officer: [To be assigned]
- System Owner: [To be assigned]
- Legal Review: [To be assigned]
