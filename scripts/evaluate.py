#!/usr/bin/env python3
"""
Verification & evaluation suite for the GDPR Compliance system.

Usage (from the gdpr-compliance-system/ directory):

    python scripts/evaluate.py                  # edge scenarios + retrieval RAGAS (no LLM cost)
    python scripts/evaluate.py --with-generation # also faithfulness + answer-relevance (uses OpenAI)
    python scripts/evaluate.py --edge-only       # only the symbolic decision-tree checks
    python scripts/evaluate.py --json out.json   # also write a machine-readable report

Retrieval metrics need the Chroma index + embedder. Generation metrics need
OPENAI_API_KEY. Edge scenarios need neither.
"""

import sys
import json
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import config
from engine import DecisionTreeEngine
from evaluation import RAGEvaluator


def hr(title: str):
    print("\n" + "=" * 72 + f"\n  {title}\n" + "=" * 72)


def run_edge(engine, evaluator) -> dict:
    hr("ΣΥΜΒΟΛΙΚΗ ΕΠΑΛΗΘΕΥΣΗ — Edge Scenarios (Decision Tree)")
    results = evaluator.run_edge_case_tests(engine)
    passed = sum(1 for r in results.values() if r["passed"])
    total = len(results)
    for name, r in results.items():
        status = "PASS" if r["passed"] else "FAIL"
        print(f"[{status}] {name:30s} -> {r['got']} (exp {r['expected']})")
        if not r["passed"]:
            if not r["result_ok"]:
                print(f"        result mismatch: got {r['got']}, expected {r['expected']}")
            if not r["articles_ok"]:
                print(f"        articles: expected {r['expected_articles']} ⊄ got {r['got_articles']}")
    print(f"\nResult: {passed}/{total} passed  ({100*passed/total:.0f}%)")

    cov = evaluator.decision_tree_coverage(engine)
    print("\nDecision-tree coverage (completeness of the edge scenarios):")
    print(f"  Nodes  : {cov['nodes']['covered']}/{cov['nodes']['total']}  ({cov['nodes']['pct']}%)")
    print(f"  Edges  : {cov['edges']['covered']}/{cov['edges']['total']}  ({cov['edges']['pct']}%)")
    print(f"  Leaves : {cov['leaves']['covered']}/{cov['leaves']['total']}  ({cov['leaves']['pct']}%)")
    if cov['nodes']['uncovered']:
        print(f"  Uncovered nodes : {', '.join(cov['nodes']['uncovered'])}")

    return {"passed": passed, "total": total, "details": results, "coverage": cov}


def run_rag(evaluator, with_generation: bool) -> dict:
    hr("RAG ΑΞΙΟΛΟΓΗΣΗ — RAGAS metrics")
    try:
        from rag.pipeline import RAGPipeline
        pipeline = RAGPipeline()
    except Exception as e:
        print(f"RAG pipeline unavailable: {e}")
        return {"available": False}

    if pipeline.collection is None:
        print("Chroma collection not found — index the PDFs first (python rag/ingestion.py).")
        return {"available": False}

    can_generate = with_generation and pipeline.chain is not None
    if with_generation and pipeline.chain is None:
        print("(--with-generation requested but no LLM chain / OPENAI_API_KEY — running retrieval-only)\n")

    header = f"{'node':5s} {'n':>2s} {'ctxRel':>7s} {'citPrec':>8s} {'citHit':>7s} {'recall':>7s}"
    if can_generate:
        header += f" {'faith':>6s} {'ansRel':>7s} {'txtCit':>7s}"
    header += f" {'overall':>8s}"
    print(header)
    print("-" * len(header))

    rows, agg = [], []
    for gold in evaluator.rag_gold:
        m = evaluator.evaluate_retrieval(pipeline, gold)
        if can_generate:
            m = evaluator.evaluate_generation(pipeline, gold, m)
        m.overall = evaluator.overall_score(m)
        agg.append(m)
        line = (f"{m.node:5s} {m.n_retrieved:>2d} {m.context_relevance:>7.2f} "
                f"{m.citation_precision:>8.2f} {m.citation_hit:>7.0f} {m.context_recall:>7.2f}")
        if can_generate:
            line += f" {m.faithfulness:>6.2f} {m.answer_relevance:>7.2f} {m.text_citation_hit:>7.0f}"
        line += f" {m.overall:>8.2f}"
        print(line)
        rows.append(m.__dict__)

    n = len(agg)
    coverage = sum(1 for m in agg if m.n_retrieved > 0) / n if n else 0.0
    def avg(attr):
        vals = [getattr(m, attr) for m in agg if getattr(m, attr) is not None]
        return sum(vals) / len(vals) if vals else 0.0

    print("-" * len(header))
    print(f"Retrieval Coverage (hit rate) : {coverage*100:.0f}%  ({sum(1 for m in agg if m.n_retrieved>0)}/{n} nodes returned sources)")
    print(f"Context Relevance   (avg)     : {avg('context_relevance'):.2f}")
    print(f"Citation Precision  (avg)     : {avg('citation_precision'):.2f}")
    print(f"Citation Hit@k      (avg)     : {avg('citation_hit'):.2f}")
    print(f"Context Recall      (avg)     : {avg('context_recall'):.2f}")
    if can_generate:
        print(f"Faithfulness        (avg)     : {avg('faithfulness'):.2f}")
        print(f"Answer Relevance    (avg)     : {avg('answer_relevance'):.2f}")
        print(f"Text Citation Prec  (avg)     : {avg('text_citation_precision'):.2f}")
        print(f"Text Citation Hit   (avg)     : {avg('text_citation_hit'):.2f}")
    print(f"Overall RAG Score   (avg)     : {avg('overall'):.2f}")

    return {
        "available": True,
        "generation": can_generate,
        "coverage": coverage,
        "averages": {
            "context_relevance": avg("context_relevance"),
            "citation_precision": avg("citation_precision"),
            "citation_hit": avg("citation_hit"),
            "context_recall": avg("context_recall"),
            "faithfulness": avg("faithfulness") if can_generate else None,
            "answer_relevance": avg("answer_relevance") if can_generate else None,
            "text_citation_precision": avg("text_citation_precision") if can_generate else None,
            "text_citation_hit": avg("text_citation_hit") if can_generate else None,
            "overall": avg("overall"),
        },
        "per_node": rows,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--with-generation", action="store_true", help="also run LLM metrics (uses OpenAI)")
    ap.add_argument("--edge-only", action="store_true", help="run only the decision-tree edge scenarios")
    ap.add_argument("--json", metavar="PATH", help="write a JSON report to PATH")
    args = ap.parse_args()

    print("\nGDPR Compliance — Verification & Evaluation Suite")

    engine = DecisionTreeEngine(config.DECISION_TREE_PATH, rag=None)
    evaluator = RAGEvaluator()

    report = {"edge": run_edge(engine, evaluator)}
    if not args.edge_only:
        report["rag"] = run_rag(evaluator, args.with_generation)

    hr("ΣΥΝΟΨΗ")
    e = report["edge"]
    print(f"Edge scenarios : {e['passed']}/{e['total']} passed")
    if report.get("rag", {}).get("available"):
        a = report["rag"]["averages"]
        print(f"RAG coverage   : {report['rag']['coverage']*100:.0f}%")
        print(f"RAG overall    : {a['overall']:.2f}")

    if args.json:
        Path(args.json).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nJSON report written to {args.json}")

    # Exit non-zero if any edge scenario failed (useful for CI).
    return 0 if report["edge"]["passed"] == report["edge"]["total"] else 1


if __name__ == "__main__":
    sys.exit(main())
