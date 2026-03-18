// RegulFlow Compliance Fix — Art. 9
// Issue: O ficheiro requirements.txt é mencionado mas não fornecido. Faltam: (1) Versões específicas das dependências (PyMuPDF, sentence-transformers, faiss-cpu, transformers, torch); (2) Procedimentos de atualização de segurança; (3) Verificação de vulnerabilidades conhecidas.
// Suggestion: Substituir instalação genérica por comando com versões fixas e adicionar verificação de segurança.
//
// Apply this code to address the compliance finding below.
// Language: python

pip install PyMuPDF==1.24.5 sentence-transformers==3.0.1 faiss-cpu==1.8.0 transformers==4.41.0 torch==2.3.0
# Verificar vulnerabilidades: pip-audit
