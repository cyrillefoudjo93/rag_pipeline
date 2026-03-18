// RegulFlow Compliance Fix — Art. 10
// Issue: Não há evidência de: (1) Avaliação de Impacto de Proteção de Dados (AIPD); (2) Mecanismos para exercer direitos de titulares de dados (acesso, retificação, eliminação); (3) Procedimentos de anonimização ou pseudonimização de dados; (4) Documentação de consentimento.
// Suggestion: Implementar função para eliminação de dados (direito ao esquecimento) e auditoria RGPD conforme Art. 10.
//
// Apply this code to address the compliance finding below.
// Language: python

def delete_personal_data(doc_id):
    # Direito ao esquecimento RGPD
    faiss_index.remove_by_id(doc_id)
    logging.info('Dados eliminados: %s', doc_id)
    return True
