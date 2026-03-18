// RegulFlow Compliance Fix — Art. 12
// Issue: Não há evidência de: (1) Mecanismos de controlo de acesso ao banco de dados vetorial; (2) Encriptação de dados em repouso ou em trânsito; (3) Procedimentos de auditoria e logging de acessos; (4) Conformidade com RGPD; (5) Política de retenção de dados dos PDFs armazenados.
// Suggestion: Implementar logging estruturado para todos os acessos ao banco vetorial e decisões do sistema conforme Art. 12.
//
// Apply this code to address the compliance finding below.
// Language: python

import logging
logging.basicConfig(level=logging.INFO, filename='ai_audit.log')
def access_vector_db(query):
    logging.info('Acesso FAISS - Query: %s', query)
    # Adicionar controlo de acesso e encriptação aqui
    return faiss_index.search(query)
