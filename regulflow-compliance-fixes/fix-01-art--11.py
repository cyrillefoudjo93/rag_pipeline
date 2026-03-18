// RegulFlow Compliance Fix — Art. 11
// Issue: O README fornece instruções de instalação e uso, mas faltam documentações essenciais: (1) Descrição das fontes de dados dos PDFs; (2) Procedimentos de validação e qualidade dos dados; (3) Documentação sobre o modelo de embeddings utilizado (sentence-transformers); (4) Políticas de retenção de dados no banco vetorial FAISS.
// Suggestion: Adicionar função para gerar documentação automática de governança de dados e qualidade para cumprir o Art. 11.
//
// Apply this code to address the compliance finding below.
// Language: python

import json
def document_data_quality():
    doc = {
        'sources': 'PDFs de diretórios locais ou uploads',
        'validation': 'Checagem de texto e qualidade de embeddings',
        'model': 'sentence-transformers/all-MiniLM-L6-v2',
        'retention': 'Máximo 365 dias no FAISS'
    }
    with open('data_governance.json', 'w') as f:
        json.dump(doc, f, indent=2)
