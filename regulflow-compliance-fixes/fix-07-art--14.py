// RegulFlow Compliance Fix — Art. 14
// Issue: Faltam elementos de governança: (1) Identificação clara do responsável pelo sistema; (2) Procedimentos de aprovação e autorização para deployment; (3) Plano de manutenção e suporte; (4) Procedimentos de escalada para problemas críticos.
// Suggestion: Adicionar hook de supervisão humana e identificação do responsável pelo sistema (Art. 14).
//
// Apply this code to address the compliance finding below.
// Language: python

RESPONSIBLE = 'João Silva (joao@empresa.pt)'
def human_oversight(decision, confidence):
    if confidence < 0.7:
        print(f'Supervisão humana requerida por {RESPONSIBLE}')
    return decision
