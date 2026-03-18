// RegulFlow Compliance Fix — Art. 9
// Issue: Não há evidência de: (1) Testes de qualidade de recuperação (relevância, precisão); (2) Testes de robustez contra entradas adversariais; (3) Procedimentos de validação de embeddings; (4) Monitorização de performance; (5) Testes de regressão.
// Suggestion: Adicionar testes de validação de recuperação e qualidade dos embeddings para gestão de riscos (Art. 9).
//
// Apply this code to address the compliance finding below.
// Language: python

def test_retrieval_quality(query, expected_docs):
    results = rag_query(query)
    score = calculate_precision(results, expected_docs)
    assert score > 0.75, 'Relevância abaixo do limiar'
    logging.info('Teste de qualidade: %s', score)
