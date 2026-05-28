import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

def yaml_check():
    import yaml
    tree = yaml.safe_load(open(ROOT / 'decision_tree.yaml', encoding='utf-8'))
    nodes = list(tree.keys())
    print('Nodes:', nodes[:5], '... total', len(nodes))
    broken = False
    for nid, node in tree.items():
        for branch in ['yes', 'no']:
            ref = node.get(branch)
            if isinstance(ref, str) and ref not in tree:
                print('BROKEN REF:', nid, branch, '->', ref)
                broken = True
    if not broken:
        print('YAML OK')

def import_check_and_dryrun():
    from models import ProcessingActivity
    from engine import DecisionTreeEngine
    eng = DecisionTreeEngine(ROOT / 'decision_tree.yaml', rag=None)
    act = ProcessingActivity(
        involves_personal_data=True,
        purpose='test',
        legal_basis='consent',
        has_privacy_notice=True,
        purpose_matches_collection=True,
        data_minimized=True,
        has_retention_policy=True,
        has_security_measures=True,
        consent_freely_given=True,
        consent_specific=True,
        consent_unambiguous=True,
        consent_informed=True,
        privacy_by_design=True,
        has_ropa=True,
        has_breach_procedure=True,
    )
    try:
        r = eng.evaluate(act)
        print('Dry-run Result:', r.result)
        print('Audit steps:', len(r.audit_trail))
    except Exception as e:
        print('Traversal error:', e)
        # Try to show partial audit if available
        audit = getattr(eng, '_audit', None)
        if audit:
            print('Partial audit trail:')
            for a in audit:
                print('-', a.node_id, a.question, a.answer)
            # show next candidate node after last audit entry
            last = audit[-1].node_id
            tree = getattr(eng, 'tree', {})
            print('Tree has nodes:', list(tree.keys())[:10], '...')
            next_candidate = tree.get(last, {})
            print('Last audited node raw:', next_candidate)
        # print current node candidates
        import traceback
        traceback.print_exc()


if __name__ == '__main__':
    yaml_check()
    import_check_and_dryrun()
