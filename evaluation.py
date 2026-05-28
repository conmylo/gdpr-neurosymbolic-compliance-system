"""
Verification & evaluation framework for the GDPR Compliance system.

Two independent tracks:

1. Symbolic verification (edge scenarios) — drives the decision-tree engine with
   hand-built answer paths and checks the terminal result + cited articles. No
   API key or index needed; validates the neuro-symbolic "symbolic" half.

2. RAG evaluation (RAGAS-style) — drives the REAL retrieval pipeline against a
   gold set of node queries and measures:

   - Retrieval Coverage (hit rate)  : does every RAG node return ≥1 source?
   - Context Relevance              : mean (1 - cosine distance) of retrieved chunks
   - Citation / Article Accuracy    : do retrieved chunks cite the legally-correct
                                       articles for that node? (precision + hit@k)
   - Context Recall                 : fraction of gold keywords present in context
   - Faithfulness        (needs LLM): are the answer's claims grounded in context?
   - Answer Relevance    (needs LLM): does the answer address the query?
                                       (cross-lingual cosine, query EN vs answer EL)

Retrieval metrics need only the embedder + Chroma index (no LLM cost). The two
generation metrics run only when a pipeline with an LLM chain is supplied.
"""

from dataclasses import dataclass, field
from typing import List, Dict, Optional
import math
import re


# --------------------------------------------------------------------------- #
# Data structures
# --------------------------------------------------------------------------- #

@dataclass
class EdgeScenario:
    name: str
    description: str
    input_data: Dict[str, str]
    expected_result: str
    expected_articles: List[str]


@dataclass
class RAGGold:
    node: str
    query: str
    expected_articles: List[str]   # article NUMBERS expected to be cited (e.g. "32")
    expected_keywords: List[str]   # substrings expected in the retrieved (Greek) text


@dataclass
class RAGMetrics:
    node: str
    n_retrieved: int
    context_relevance: float          # 0-1
    citation_precision: float         # 0-1 (article-bearing chunks)
    citation_hit: float               # 0/1 (≥1 correct article retrieved)
    context_recall: float             # 0-1
    faithfulness: Optional[float] = None       # 0-1 (LLM track)
    answer_relevance: Optional[float] = None   # 0-1 (LLM track)
    text_citation_precision: Optional[float] = None  # 0-1: correct articles among those the ANSWER cites
    text_citation_hit: Optional[float] = None        # 0/1: answer cites ≥1 correct article
    overall: float = 0.0


# --------------------------------------------------------------------------- #
# Evaluator
# --------------------------------------------------------------------------- #

class RAGEvaluator:
    def __init__(self):
        self.edge_cases: List[EdgeScenario] = self._edge_cases()
        self.rag_gold: List[RAGGold] = self._rag_gold()

    # ----- symbolic edge scenarios ----------------------------------------- #

    @staticmethod
    def _norm(v):
        # The YAML parses yes/no answer values as booleans; scenarios author them
        # as readable "yes"/"no" strings. Other values (partial, contract, ...) pass through.
        if v == "yes":
            return True
        if v == "no":
            return False
        return v

    def run_edge_case_tests(self, engine) -> Dict[str, dict]:
        results: Dict[str, dict] = {}
        for sc in self.edge_cases:
            data = {k: self._norm(v) for k, v in sc.input_data.items()}
            res = engine.evaluate_deterministic(data)
            got = res.result if res else None
            got_articles = res.articles if res else []
            result_ok = got == sc.expected_result
            # article check: every expected article is present in the result
            articles_ok = all(a in got_articles for a in sc.expected_articles) if sc.expected_articles else True
            results[sc.name] = {
                "passed": bool(result_ok and articles_ok),
                "result_ok": result_ok,
                "articles_ok": articles_ok,
                "expected": sc.expected_result,
                "got": got,
                "expected_articles": sc.expected_articles,
                "got_articles": got_articles,
                "description": sc.description,
            }
        return results

    # ----- RAG retrieval metrics (no LLM) ---------------------------------- #

    def evaluate_retrieval(self, pipeline, gold: RAGGold) -> RAGMetrics:
        docs, metas, distances = pipeline.retrieve(gold.query, gold.node)
        n = len(docs)

        # Context relevance: mean (1 - cosine distance), clamped to [0, 1].
        if distances:
            rels = [1.0 - min(max(float(d), 0.0), 1.0) for d in distances]
            context_relevance = sum(rels) / len(rels)
        else:
            context_relevance = 0.0

        # Citation accuracy over chunks that carry an article number.
        expected = set(gold.expected_articles)
        article_chunks = [m for m in metas if (m.get("article") or "")]
        correct = [m for m in article_chunks if m.get("article") in expected]
        citation_precision = (len(correct) / len(article_chunks)) if article_chunks else 0.0
        citation_hit = 1.0 if correct else 0.0

        # Context recall: gold keywords present in the combined retrieved text.
        combined = " ".join(docs).lower()
        kws = gold.expected_keywords or []
        found = sum(1 for k in kws if k.lower() in combined)
        context_recall = (found / len(kws)) if kws else 0.0

        return RAGMetrics(
            node=gold.node,
            n_retrieved=n,
            context_relevance=round(context_relevance, 3),
            citation_precision=round(citation_precision, 3),
            citation_hit=citation_hit,
            context_recall=round(context_recall, 3),
        )

    # ----- RAG generation metrics (need LLM) ------------------------------- #

    def evaluate_generation(self, pipeline, gold: RAGGold, metrics: RAGMetrics) -> RAGMetrics:
        expl = pipeline.retrieve_and_generate(query=gold.query, articles=[], node_id=gold.node)
        answer = expl.text or ""
        docs, _metas, _d = pipeline.retrieve(gold.query, gold.node)

        metrics.faithfulness = round(self._faithfulness(answer, docs), 3)
        metrics.answer_relevance = round(self._answer_relevance(pipeline, gold.query, answer), 3)
        tp, th = self._citation_in_text(answer, set(gold.expected_articles))
        metrics.text_citation_precision = round(tp, 3)
        metrics.text_citation_hit = th
        return metrics

    # Article references the GENERATED answer makes (e.g. "Άρθρο 7", "Art. 32").
    _ARTICLE_REF = re.compile(r"(?:[ΑΆαά]ρθρ\w*|art(?:icle)?\.?)\s*(\d+)", re.IGNORECASE | re.UNICODE)

    def _citation_in_text(self, answer: str, expected: set) -> tuple[float, float]:
        cited = set(self._ARTICLE_REF.findall(answer or ""))
        if not cited:
            return 0.0, 0.0
        correct = cited & expected
        precision = len(correct) / len(cited)
        hit = 1.0 if correct else 0.0
        return precision, hit

    def _faithfulness(self, answer: str, docs: List[str]) -> float:
        claims = [s.strip() for s in re.split(r"(?<=[.!?·])\s+", answer) if len(s.strip()) > 15]
        if not claims or not docs:
            return 0.0
        grounded = 0
        for claim in claims:
            cterms = set(re.findall(r"\w+", claim.lower()))
            if not cterms:
                continue
            for doc in docs:
                dterms = set(re.findall(r"\w+", doc.lower()))
                if len(cterms & dterms) >= 0.5 * len(cterms):
                    grounded += 1
                    break
        return grounded / len(claims)

    def _answer_relevance(self, pipeline, query: str, answer: str) -> float:
        # Cross-lingual: query is English, answer is Greek — use embedding cosine.
        if not answer:
            return 0.0
        try:
            qv = pipeline.embedder.encode([query])[0]
            av = pipeline.embedder.encode([answer])[0]
            dot = sum(a * b for a, b in zip(qv, av))
            nq = math.sqrt(sum(a * a for a in qv))
            na = math.sqrt(sum(b * b for b in av))
            return max(0.0, min(1.0, dot / (nq * na))) if nq and na else 0.0
        except Exception:
            return 0.0

    # ----- aggregate ------------------------------------------------------- #

    @staticmethod
    def overall_score(m: RAGMetrics) -> float:
        comps = [
            (m.context_relevance, 0.25),
            (m.citation_hit,      0.30),
            (m.context_recall,    0.20),
        ]
        if m.faithfulness is not None:
            comps.append((m.faithfulness, 0.15))
        if m.answer_relevance is not None:
            comps.append((m.answer_relevance, 0.10))
        if m.text_citation_hit is not None:
            comps.append((m.text_citation_hit, 0.15))
        wsum = sum(w for _, w in comps)
        return round(sum(v * w for v, w in comps) / wsum, 3) if wsum else 0.0

    # ----- decision-tree coverage (completeness of the symbolic verification) - #

    def decision_tree_coverage(self, engine) -> dict:
        """How much of the decision tree the edge scenarios exercise.

        - node coverage : distinct question nodes visited / all question nodes
        - edge coverage : distinct (node, option) answers taken / all options
        - leaf coverage : distinct terminal (result) branches reached / all of them
        """
        tree = engine.tree
        question_nodes = [nid for nid, n in tree.items() if isinstance(n, dict) and "options" in n]

        all_edges, leaf_edges = set(), set()
        for nid in question_nodes:
            for opt in tree[nid]["options"]:
                edge = (nid, opt.get("label"))
                all_edges.add(edge)
                nxt = opt.get("next")
                if isinstance(nxt, dict) and "result" in nxt:
                    leaf_edges.add(edge)

        seen_nodes, seen_edges = set(), set()
        for sc in self.edge_cases:
            data = {k: self._norm(v) for k, v in sc.input_data.items()}
            res = engine.evaluate_deterministic(data)
            if not res:
                continue
            for e in res.audit_trail:
                seen_nodes.add(e.node_id)
                seen_edges.add((e.node_id, e.answer))

        seen_edges &= all_edges
        seen_leaves = seen_edges & leaf_edges

        def block(covered, total):
            return {"covered": len(covered), "total": len(total),
                    "pct": round(100 * len(covered) / len(total), 1) if total else 0.0}

        out = {
            "nodes": {**block(seen_nodes, question_nodes),
                      "uncovered": sorted(set(question_nodes) - seen_nodes)},
            "edges": {**block(seen_edges, all_edges)},
            "leaves": {**block(seen_leaves, leaf_edges),
                       "uncovered": sorted(leaf_edges - seen_leaves)},
        }
        return out

    # ----- gold / scenarios ------------------------------------------------ #

    def _rag_gold(self) -> List[RAGGold]:
        return [
            RAGGold("E2",  "child consent age 15 minor information society services parental consent",
                    ["8", "21"], ["ανήλικ", "15", "συγκατάθεσ"]),
            RAGGold("E10", "security measures encryption pseudonymization technical organisational Article 32",
                    ["5", "32"], ["ασφάλει", "μέτρα", "επεξεργασ"]),
            RAGGold("E13", "freely given consent bargaining imbalance Article 7",
                    ["6", "7"], ["συγκατάθεσ", "ελεύθ"]),
            RAGGold("E16", "informed consent prior information Article 7 Article 13",
                    ["7", "13"], ["συγκατάθεσ", "ενημ"]),
            RAGGold("E22", "special categories sensitive data exception Article 9 Article 10",
                    ["9", "10", "17"], ["ειδικ", "κατηγορ"]),
            RAGGold("E23", "data protection by design and by default Article 25",
                    ["5", "25"], ["σχεδιασμ", "προστασ"]),
            RAGGold("E24", "records of processing activities ROPA Article 30",
                    ["30"], ["αρχείο", "δραστηριοτ"]),
            RAGGold("E25", "data protection impact assessment DPIA high risk Article 35",
                    ["35"], ["εκτίμησ", "αντικτύπ"]),
            RAGGold("E26", "data protection officer DPO designation Article 37",
                    ["37", "38", "39"], ["υπεύθυν", "προστασ"]),
            RAGGold("E27", "processor controller contract DPA Article 28",
                    ["28", "32"], ["εκτελ", "επεξεργασ"]),
            RAGGold("E28", "personal data breach notification 72 hours Article 33 Article 34",
                    ["33", "34"], ["παραβίασ", "γνωστοποίησ"]),
        ]

    def _edge_cases(self) -> List[EdgeScenario]:
        # A fully-compliant, non-sensitive, consent-based happy path. Each
        # safeguards/violation scenario derives from this by flipping one answer.
        happy = {
            "E1": "yes", "E1a": "no", "E2": "no", "E3": "no",
            "E4": "yes", "E5": "yes", "E6": "yes", "E7": "yes", "E8": "yes",
            "E9": "yes", "E10": "yes", "E11": "yes", "E12": "yes",
            "E13": "yes", "E14": "yes", "E15": "yes", "E16": "yes",
            "E17": "no", "E17a": "no", "E23": "yes", "E24": "yes",
            "E25": "yes", "E26": "yes", "E27": "ok", "E28": "yes",
        }

        def variant(**overrides):
            d = dict(happy)
            d.update(overrides)
            return d

        # Shared building blocks for the non-consent (Art.6) and special-category
        # (Art.9) branches, used to reach the alternative legal-basis nodes.
        principles = {
            "E1": "yes", "E1a": "no", "E2": "no", "E3": "no",
            "E4": "yes", "E5": "yes", "E6": "yes", "E7": "yes",
            "E8": "yes", "E9": "yes", "E10": "yes", "E11": "yes",
        }
        obligations_ok = {"E23": "yes", "E24": "yes", "E25": "yes",
                          "E26": "yes", "E27": "ok", "E28": "yes"}

        def nonconsent(basis, **rest):
            d = dict(principles)
            d.update({"E12": "no", "E18": basis})
            d.update(rest)
            return d

        def sensitive_e22(exception, **rest):
            # Sensitive data (E3=yes) on a contract basis routes E18a→E22.
            d = dict(principles)
            d.update({"E3": "yes", "E12": "no", "E18": "contract", "E18a": "yes", "E22": exception})
            d.update(rest)
            return d

        return [
            EdgeScenario("no_personal_data", "Δεν αφορά φυσικό πρόσωπο — εκτός πεδίου",
                         {"E1": "no"}, "ALLOWED", ["GDPR Art.2(1)"]),
            EdgeScenario("fully_anonymized", "Πλήρως ανωνυμοποιημένα — εκτός πεδίου",
                         {"E1": "yes", "E1a": "yes"}, "ALLOWED", ["GDPR Recital 26"]),
            EdgeScenario("child_no_parental_consent", "Ανήλικος <15 χωρίς γονική συναίνεση",
                         {"E1": "yes", "E1a": "no", "E2": "yes", "E2a": "no"},
                         "NOT_ALLOWED", ["GDPR Art.8", "ν.4624/2019 Άρθρο 21"]),
            EdgeScenario("lawfulness_violation", "Παραβίαση αρχής νομιμότητας (E4)",
                         {"E1": "yes", "E1a": "no", "E2": "no", "E3": "no", "E4": "no"},
                         "NOT_ALLOWED", ["GDPR Art.5(1)(a)"]),
            EdgeScenario("transparency_absent", "Πλήρης απουσία ενημέρωσης (E5)",
                         {"E1": "yes", "E1a": "no", "E2": "no", "E3": "no", "E4": "yes", "E5": "no"},
                         "NOT_ALLOWED", ["GDPR Art.5(1)(a)", "GDPR Art.13", "GDPR Art.14"]),
            EdgeScenario("transparency_partial", "Μερική ενημέρωση — με εγγυήσεις (E5)",
                         {"E1": "yes", "E1a": "no", "E2": "no", "E3": "no", "E4": "yes", "E5": "partial"},
                         "ALLOWED_WITH_SAFEGUARDS", ["GDPR Art.13", "GDPR Art.14"]),
            EdgeScenario("purpose_incompatible", "Ασύμβατος σκοπός (E6)",
                         {"E1": "yes", "E1a": "no", "E2": "no", "E3": "no", "E4": "yes", "E5": "yes", "E6": "no"},
                         "NOT_ALLOWED", ["GDPR Art.5(1)(b)", "GDPR Art.6(4)"]),
            EdgeScenario("minimization_gap", "Έλλειψη ελαχιστοποίησης — με εγγυήσεις (E7)",
                         {"E1": "yes", "E1a": "no", "E2": "no", "E3": "no", "E4": "yes", "E5": "yes",
                          "E6": "yes", "E7": "no"},
                         "ALLOWED_WITH_SAFEGUARDS", ["GDPR Art.5(1)(c)"]),
            EdgeScenario("security_absent", "Απουσία μέτρων ασφάλειας (E10)",
                         {"E1": "yes", "E1a": "no", "E2": "no", "E3": "no", "E4": "yes", "E5": "yes",
                          "E6": "yes", "E7": "yes", "E8": "yes", "E9": "yes", "E10": "no"},
                         "NOT_ALLOWED", ["GDPR Art.5(1)(f)", "GDPR Art.32"]),
            EdgeScenario("security_partial", "Μερικά μέτρα ασφάλειας — με εγγυήσεις (E10)",
                         {"E1": "yes", "E1a": "no", "E2": "no", "E3": "no", "E4": "yes", "E5": "yes",
                          "E6": "yes", "E7": "yes", "E8": "yes", "E9": "yes", "E10": "partial"},
                         "ALLOWED_WITH_SAFEGUARDS", ["GDPR Art.32"]),
            EdgeScenario("consent_not_free", "Μη ελεύθερη συγκατάθεση (E13)",
                         {"E1": "yes", "E1a": "no", "E2": "no", "E3": "no", "E4": "yes", "E5": "yes",
                          "E6": "yes", "E7": "yes", "E8": "yes", "E9": "yes", "E10": "yes", "E11": "yes",
                          "E12": "yes", "E13": "no"},
                         "NOT_ALLOWED", ["GDPR Art.7"]),
            EdgeScenario("special_category_no_exception", "Ευαίσθητα χωρίς εξαίρεση Art.9(2) (E22)",
                         {"E1": "yes", "E1a": "no", "E2": "no", "E3": "yes", "E4": "yes", "E5": "yes",
                          "E6": "yes", "E7": "yes", "E8": "yes", "E9": "yes", "E10": "yes", "E11": "yes",
                          "E12": "no", "E18": "contract", "E18a": "yes", "E22": "none"},
                         "NOT_ALLOWED", ["GDPR Art.9(2)", "GDPR Art.10"]),
            EdgeScenario("dpia_missing", "Απαιτείται DPIA, δεν έγινε — με εγγυήσεις (E25)",
                         variant(E25="no"), "ALLOWED_WITH_SAFEGUARDS", ["GDPR Art.35"]),
            EdgeScenario("dpo_missing", "Απαιτείται DPO, δεν ορίστηκε — με εγγυήσεις (E26)",
                         variant(E26="no"), "ALLOWED_WITH_SAFEGUARDS", ["GDPR Art.37"]),
            EdgeScenario("processor_without_dpa", "Εκτελών χωρίς DPA — με εγγυήσεις (E27)",
                         variant(E27="missing_dpa"), "ALLOWED_WITH_SAFEGUARDS", ["GDPR Art.28"]),
            EdgeScenario("breach_no_procedure", "Χωρίς διαδικασία παραβίασης — με εγγυήσεις (E28)",
                         variant(E28="no"), "ALLOWED_WITH_SAFEGUARDS", ["GDPR Art.33", "GDPR Art.34"]),
            EdgeScenario("fully_compliant", "Πλήρης συμμόρφωση (happy path)",
                         dict(happy), "ALLOWED", ["GDPR Art.33", "GDPR Art.34"]),

            # --- Alternative legal bases Art.6(1) (E18b–E18e) ---------------- #
            EdgeScenario("legal_obligation_invalid", "Έννομη υποχρέωση χωρίς νομική διάταξη (E18b)",
                         nonconsent("legal_obligation", E18b="no"),
                         "NOT_ALLOWED", ["GDPR Art.6(1)(c)"]),
            EdgeScenario("legal_obligation_ok", "Έγκυρη έννομη υποχρέωση (E18b)",
                         nonconsent("legal_obligation", E18b="yes", **obligations_ok),
                         "ALLOWED", ["GDPR Art.33", "GDPR Art.34"]),
            EdgeScenario("vital_interest_invalid", "Ζωτικό συμφέρον χωρίς κριτήριο (E18c)",
                         nonconsent("vital_interest", E18c="no"),
                         "NOT_ALLOWED", ["GDPR Art.6(1)(d)"]),
            EdgeScenario("vital_interest_ok", "Έγκυρο ζωτικό συμφέρον (E18c)",
                         nonconsent("vital_interest", E18c="yes", **obligations_ok),
                         "ALLOWED", ["GDPR Art.33", "GDPR Art.34"]),
            EdgeScenario("public_interest_invalid", "Δημόσιο συμφέρον χωρίς νομική πράξη (E18d)",
                         nonconsent("public_interest", E18d="no"),
                         "NOT_ALLOWED", ["GDPR Art.6(1)(e)"]),
            EdgeScenario("public_interest_ok", "Έγκυρο δημόσιο συμφέρον (E18d)",
                         nonconsent("public_interest", E18d="yes", **obligations_ok),
                         "ALLOWED", ["GDPR Art.33", "GDPR Art.34"]),
            EdgeScenario("legitimate_interest_invalid", "Έννομο συμφέρον που δεν υπερισχύει (E18e)",
                         nonconsent("legitimate_interest", E18e="no"),
                         "NOT_ALLOWED", ["GDPR Art.6(1)(f)"]),
            EdgeScenario("legitimate_interest_ok", "Έγκυρο έννομο συμφέρον με στάθμιση (E18e)",
                         nonconsent("legitimate_interest", E18e="yes", **obligations_ok),
                         "ALLOWED", ["GDPR Art.33", "GDPR Art.34"]),

            # --- Special-category exceptions Art.9(2) (E22a, E22b) ----------- #
            EdgeScenario("sensitive_explicit_consent_invalid", "Άκυρη ρητή συγκατάθεση ευαίσθητων (E22a)",
                         sensitive_e22("explicit_consent", E22a="no"),
                         "NOT_ALLOWED", ["GDPR Art.9(2)(a)"]),
            EdgeScenario("sensitive_explicit_consent_ok", "Έγκυρη ρητή συγκατάθεση ευαίσθητων (E22a)",
                         sensitive_e22("explicit_consent", E22a="yes", **obligations_ok),
                         "ALLOWED", ["GDPR Art.33", "GDPR Art.34"]),
            EdgeScenario("sensitive_other_exception_invalid", "Μη πλήρωση εξαίρεσης ευαίσθητων (E22b)",
                         sensitive_e22("other_exceptions", E22b="no"),
                         "NOT_ALLOWED", ["GDPR Art.9(2)"]),
            EdgeScenario("sensitive_other_exception_ok", "Έγκυρη εξαίρεση ευαίσθητων (E22b)",
                         sensitive_e22("other_exceptions", E22b="yes", **obligations_ok),
                         "ALLOWED", ["GDPR Art.33", "GDPR Art.34"]),
        ]
