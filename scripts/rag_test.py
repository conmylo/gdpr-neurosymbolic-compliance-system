import sys
from pathlib import Path
# Ensure project root is on sys.path when running this script from the scripts/ directory
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app import load_engine
from models import ProcessingActivity
import json

eng = load_engine()
print('RAG enabled:', getattr(eng.rag, 'enabled', False))
print('Collection present:', getattr(eng.rag, 'collection', None) is not None)
print('Chain present:', getattr(eng.rag, 'chain', None) is not None)

act = ProcessingActivity(
    involves_personal_data=True,
    is_fully_anonymized=False,
    data_subject_age=10,
    is_iss_service=True,
)
res = eng.evaluate(act)
print('Explanations count:', len(res.explanations))
out = []
for e in res.explanations:
    out.append({
        'node_id': e.node_id,
        'sources': e.sources,
        'source_confidences': e.source_confidences,
        'text': e.text[:300] + ('...' if len(e.text) > 300 else ''),
    })
print(json.dumps(out, ensure_ascii=False, indent=2))
print('\nAudit trail:')
for a in res.audit_trail:
    print(a.node_id, a.question, a.answer)
print('\nResult reason:', res.reason)

print('\nDirect retrieve_and_generate test for E2:')
try:
    node_query = 'child consent age information society services GDPR article 8 Greece law 4624'
    expl = eng.rag.retrieve_and_generate(query=node_query, articles=['GDPR Art.8', 'ν.4624/2019 Άρθρο 21'], node_id='E2')
    print('Direct expl sources:', expl.sources)
    print('Direct expl confidences:', expl.source_confidences)
    print('Direct expl text:', expl.text[:400])
except Exception as e:
    import traceback
    traceback.print_exc()

