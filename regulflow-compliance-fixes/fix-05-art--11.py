// RegulFlow Compliance Fix — Art. 11
// Issue: Faltam documentações críticas: (1) Diagrama de arquitetura do pipeline; (2) Descrição detalhada do fluxo de processamento (extração PDF → embeddings → armazenamento FAISS → recuperação); (3) Especificação do modelo de embeddings utilizado; (4) Documentação de APIs e guia de troubleshooting.
// Suggestion: Adicionar comentários de documentação técnica do fluxo e arquitetura conforme Art. 11.
//
// Apply this code to address the compliance finding below.
// Language: python

# Arquitetura RAG (Art. 11):
# 1. PDF -> PyMuPDF.extract_text()
# 2. sentence-transformers -> embeddings
# 3. FAISS index.add()
# 4. similarity_search()
