import re
import streamlit as st
from models import ComplianceResult, ComplianceSummary
from engine import DecisionTreeEngine
import config


st.set_page_config(page_title="GDPR Compliance Checker", page_icon="🛡️", layout="wide")


# --------------------------------------------------------------------------- #
# Styling
# --------------------------------------------------------------------------- #

def inject_css():
    st.markdown(
        """
        <style>
        .block-container { padding-top: 2.2rem; max-width: 1100px; }
        .hero {
            border-radius: 16px; padding: 1.4rem 1.6rem; margin-bottom: 1.2rem;
            color: #fff; box-shadow: 0 6px 20px rgba(0,0,0,.12);
        }
        .hero h2 { margin: 0; font-size: 1.7rem; }
        .hero p  { margin: .35rem 0 0; opacity: .95; }
        .card {
            border: 1px solid #e6e6ef; border-radius: 14px; padding: 1.2rem 1.4rem;
            background: #fff; box-shadow: 0 2px 10px rgba(0,0,0,.04); margin-bottom: 1rem;
        }
        .narrative { font-size: 1.05rem; line-height: 1.7; }
        .chip {
            display: inline-block; padding: .25rem .7rem; margin: .2rem .25rem .2rem 0;
            border-radius: 999px; font-size: .82rem; font-weight: 600;
        }
        .chip-ok   { background: #e7f6ec; color: #1b7e3c; border: 1px solid #b6e2c4; }
        .chip-bad  { background: #fdeaea; color: #c0392b; border: 1px solid #f3b5b0; }
        .chip-warn { background: #fff4e2; color: #b9770e; border: 1px solid #f4d9a6; }
        .section-title { font-weight: 700; font-size: 1.05rem; margin: .2rem 0 .5rem; }
        .audit-row {
            display: flex; align-items: center; gap: .6rem; padding: .35rem 0;
            border-bottom: 1px dashed #ececf2;
        }
        .audit-q { color: #444; font-size: .92rem; }
        .pill { font-size: .78rem; font-weight: 700; padding: .1rem .55rem; border-radius: 8px; }
        </style>
        """,
        unsafe_allow_html=True,
    )


inject_css()


@st.cache_resource
def load_engine() -> DecisionTreeEngine:
    try:
        from rag.pipeline import RAGPipeline
        rag = RAGPipeline()
    except Exception:
        rag = None
    return DecisionTreeEngine(config.DECISION_TREE_PATH, rag=rag)


engine = load_engine()

rag_enabled = False
rag_message = "RAG μη διαθέσιμο."
if engine.rag is None:
    rag_message = "Το RAG pipeline δεν αρχικοποιήθηκε (λείπει OpenAI ή Chroma)."
elif getattr(engine.rag, "enabled", False):
    rag_enabled = True
    rag_message = "RAG ενεργό: OpenAI + ανάκτηση νομικών πηγών."
elif engine.rag.collection is None:
    rag_message = "RAG ανενεργό: δεν βρέθηκε Chroma collection. Κάντε index τα PDF."
elif engine.rag.chain is None:
    rag_message = "RAG ανενεργό: OpenAI client μη διαθέσιμος ή λείπει OPENAI_API_KEY."


if "current_node" not in st.session_state:
    st.session_state.current_node = "E1"
if "node_answers" not in st.session_state:
    st.session_state.node_answers = {}
if "path" not in st.session_state:
    st.session_state.path = []
if "result" not in st.session_state:
    st.session_state.result = None


STATUS = {
    "ALLOWED":                 {"label": "Επιτρέπεται", "icon": "✅", "grad": "linear-gradient(135deg,#1b9e51,#15803d)"},
    "NOT_ALLOWED":             {"label": "Δεν Επιτρέπεται", "icon": "⛔", "grad": "linear-gradient(135deg,#e05a4d,#c0392b)"},
    "ALLOWED_WITH_SAFEGUARDS": {"label": "Επιτρέπεται με Εγγυήσεις", "icon": "⚠️", "grad": "linear-gradient(135deg,#f0a93b,#d9822b)"},
}


# --------------------------------------------------------------------------- #
# Remediation actions (the "ZZZ" — what to do to become compliant)
# --------------------------------------------------------------------------- #

REMEDIATION: dict[str, str] = {
    "E2a":  "λάβετε επαληθεύσιμη γονική συναίνεση πριν επεξεργαστείτε δεδομένα ανηλίκου κάτω των 15 ετών",
    "E4":   "τεκμηριώστε νόμιμη και θεμιτή βάση επεξεργασίας ώστε να μην βλάπτονται αδικαιολόγητα τα συμφέροντα του υποκειμένου",
    "E5":   "συμπληρώστε την ενημέρωση του υποκειμένου (σκοπός, νομική βάση, υπεύθυνος, δικαιώματα) κατά τα Άρθρα 13-14",
    "E6":   "επανεξετάστε τη συμβατότητα του σκοπού ή εξασφαλίστε νέα νομική βάση για τον νέο σκοπό",
    "E7":   "περιορίστε τα συλλεγόμενα δεδομένα στα απολύτως αναγκαία για τον σκοπό (αρχή ελαχιστοποίησης)",
    "E8":   "θεσπίστε διαδικασία διόρθωσης/διαγραφής ανακριβών δεδομένων και τακτικής επικαιροποίησης",
    "E9":   "ορίστε πολιτική διατήρησης με συγκεκριμένες περιόδους και διαδικασία διαγραφής/ανωνυμοποίησης",
    "E10":  "εφαρμόστε κατάλληλα τεχνικά και οργανωτικά μέτρα ασφάλειας (κρυπτογράφηση, έλεγχο πρόσβασης) κατά το Άρθρο 32",
    "E11":  "τεκμηριώστε τη συμμόρφωση (πολιτικές, αρχεία, εκπαίδευση) ώστε να αποδεικνύεται η λογοδοσία",
    "E13":  "εξασφαλίστε ότι η συγκατάθεση δίνεται ελεύθερα, χωρίς εξαναγκασμό ή αρνητικές συνέπειες",
    "E14":  "ζητήστε ξεχωριστή, ειδική συγκατάθεση για κάθε συγκεκριμένο σκοπό",
    "E15":  "λάβετε συγκατάθεση με σαφή καταφατική ενέργεια (όχι προ-συμπληρωμένα πεδία ή σιωπή)",
    "E16":  "παρέχετε πλήρη ενημέρωση στο υποκείμενο πριν τη λήψη της συγκατάθεσης",
    "E17":  "διασφαλίστε ότι μετά την ανάκληση παύει κάθε επεξεργασία που βασιζόταν στη συγκατάθεση",
    "E17a": "άρετε τις λοιπές παραβιάσεις GDPR/ν.4624/2019 που καθιστούν παράνομη την επεξεργασία",
    "E18":  "προσδιορίστε και τεκμηριώστε έγκυρη νομική βάση του Άρθρου 6(1)",
    "E18a": "τεκμηριώστε ότι η επεξεργασία είναι αντικειμενικά αναγκαία για τη σύμβαση ή επιλέξτε άλλη νομική βάση",
    "E18b": "προσδιορίστε τη συγκεκριμένη νομική διάταξη που επιβάλλει την επεξεργασία",
    "E18c": "τεκμηριώστε τον άμεσο κίνδυνο ζωής ή επιλέξτε άλλη νομική βάση",
    "E18d": "τεκμηριώστε τη νομική πράξη που αναθέτει το καθήκον δημοσίου συμφέροντος",
    "E18e": "διενεργήστε και τεκμηριώστε στάθμιση εννόμου συμφέροντος (LIA) έναντι των δικαιωμάτων του υποκειμένου",
    "E22":  "προσδιορίστε εφαρμοστέα εξαίρεση του Άρθρου 9(2)/10 GDPR (ή ν.4624/2019) για τα ευαίσθητα δεδομένα",
    "E22a": "λάβετε έγκυρη ρητή συγκατάθεση (ειδική, ρητή, αδιαμφισβήτητη, ανακλήσιμη) για τα ευαίσθητα δεδομένα",
    "E22b": "τεκμηριώστε ότι πληρούνται οι προϋποθέσεις της εξαίρεσης και οι εξειδικεύσεις ν.4624/2019",
    "E23":  "ενσωματώστε εγγυήσεις Privacy by Design & by Default (Άρθρο 25)",
    "E24":  "τηρήστε αρχείο δραστηριοτήτων επεξεργασίας (ROPA) με όλα τα στοιχεία του Άρθρου 30(1)",
    "E25":  "διενεργήστε Εκτίμηση Αντικτύπου για την Προστασία Δεδομένων (DPIA)",
    "E26":  "ορίστε Υπεύθυνο Προστασίας Δεδομένων (DPO)",
    "E27":  "συνάψτε σύμβαση επεξεργασίας (DPA) με όλα τα στοιχεία του Άρθρου 28(3)",
    "E28":  "θεσπίστε διαδικασία γνωστοποίησης παραβίασης (72 ώρες στην ΑΠΔΠΧ, ενημέρωση υποκειμένου σε υψηλό κίνδυνο)",
}


def reset_assessment():
    st.session_state.current_node = "E1"
    st.session_state.node_answers = {}
    st.session_state.path = []
    st.session_state.result = None


def attempt_tree_exit():
    result = engine.evaluate_deterministic(st.session_state.node_answers)
    if result:
        st.session_state.result = result
        st.session_state.current_node = None
        st.rerun()
    return result


def _resolve_next_spec(next_spec, answers):
    if isinstance(next_spec, str):
        return next_spec
    if isinstance(next_spec, dict):
        if "result" in next_spec:
            return next_spec
        for condition in next_spec.get("conditions", []):
            if "if_node" in condition and answers.get(condition["if_node"]) == condition.get("equals"):
                return condition.get("then")
            if "else" in condition:
                return condition.get("else")
    return None


def _format_answer(answer):
    if isinstance(answer, str):
        return answer
    return "Ναι" if answer else "Όχι"


# --------------------------------------------------------------------------- #
# Compliance narrative — classifies each visited node by the decision tree's
# actual outcome semantics (continue = passed, NOT_ALLOWED = violation,
# ALLOWED_WITH_SAFEGUARDS = conditional) and weaves a single readable text.
# --------------------------------------------------------------------------- #

def _node_topic(question: str) -> str:
    q = re.sub(r"^E\d+[α-ωa-z]*\s*[:\.\-]\s*", "", (question or "").strip())
    q = re.split(r"[\(\.;?]", q)[0].strip()
    return q or (question or "").strip()


def _chosen_option(node: dict, answer_label):
    for opt in node.get("options", []):
        if opt.get("label") == answer_label:
            return opt
    return None


def _option_outcome(opt: dict | None):
    nxt = opt.get("next") if opt else None
    if isinstance(nxt, dict) and "result" in nxt:
        return nxt["result"], nxt.get("reason", ""), nxt.get("articles", [])
    return "CONTINUE", "", []


def _node_can_fail(node: dict) -> bool:
    for opt in node.get("options", []):
        nxt = opt.get("next")
        if isinstance(nxt, dict) and nxt.get("result") in ("NOT_ALLOWED", "ALLOWED_WITH_SAFEGUARDS"):
            return True
    return False


def _greek_join(items: list[str]) -> str:
    items = [i for i in items if i]
    if not items:
        return ""
    if len(items) == 1:
        return items[0]
    return ", ".join(items[:-1]) + " και " + items[-1]


def _classify(result: ComplianceResult, tree: dict):
    complied, violated, conditional, remediations = [], [], [], []
    seen = set()
    for entry in result.audit_trail:
        node = tree.get(entry.node_id, {})
        status, reason, _arts = _option_outcome(_chosen_option(node, entry.answer))
        topic = _node_topic(node.get("question", entry.node_id))
        if status == "CONTINUE":
            if _node_can_fail(node) and node.get("node_group") != "scope" and topic not in seen:
                complied.append(topic)
                seen.add(topic)
        elif status == "NOT_ALLOWED":
            violated.append(topic)
            remediations.append(REMEDIATION.get(entry.node_id) or reason)
        elif status == "ALLOWED_WITH_SAFEGUARDS":
            conditional.append(topic)
            remediations.append(REMEDIATION.get(entry.node_id) or reason)
    return complied, violated, conditional, remediations


def _build_narrative(result: ComplianceResult, complied, violated, conditional, remediations) -> str:
    parts: list[str] = []

    if complied:
        parts.append(f"**Συμμορφώνεσαι** με τις εξής απαιτήσεις: {_greek_join(complied)}.")
    elif result.result != "NOT_ALLOWED":
        parts.append("Οι βασικές προϋποθέσεις εφαρμογής εξετάστηκαν.")

    if violated:
        parts.append(f"Ωστόσο, **δεν συμμορφώνεσαι** με: {_greek_join(violated)}.")
    if conditional:
        parts.append(f"Η επεξεργασία επιτρέπεται **υπό προϋποθέσεις** — εκκρεμεί: {_greek_join(conditional)}.")

    if remediations:
        if len(remediations) == 1:
            parts.append(f"Για να συμμορφωθείς, χρειάζεται να {remediations[0]}.")
        else:
            steps = " ".join(f"({i + 1}) να {r}·" for i, r in enumerate(remediations))
            parts.append(f"Για να συμμορφωθείς, χρειάζεται: {steps}".rstrip("·") + ".")

    if not violated and not conditional:
        parts.append("Δεν εντοπίστηκαν παραβιάσεις — η επεξεργασία είναι σύννομη.")

    return " ".join(parts)


def _generate_compliance_summary(result: ComplianceResult) -> ComplianceSummary:
    complied, violated, conditional, remediations = _classify(result, engine.tree)
    narrative = _build_narrative(result, complied, violated, conditional, remediations)
    return ComplianceSummary(
        overall_result=result.result,
        compliant_areas=complied,
        non_compliant_areas=violated,
        conditional_areas=conditional,
        critical_gaps=violated,
        recommended_actions=remediations,
        primary_articles=result.articles,
        processing_activities=[],
        assessment_depth="standard",
        confidence_level=0.9,
        generated_explanation=narrative,
    )


# --------------------------------------------------------------------------- #
# Questionnaire
# --------------------------------------------------------------------------- #

GROUP_LABELS = {
    "scope": "Πεδίο εφαρμογής",
    "special_categories": "Ειδικές κατηγορίες",
    "principles": "Αρχές επεξεργασίας",
    "legal_basis": "Νομική βάση",
    "obligations": "Υποχρεώσεις υπευθύνου",
}


def render_current_node():
    node_id = st.session_state.current_node
    node = engine.tree[node_id]

    total = len(engine.tree)
    answered = len(st.session_state.node_answers)
    st.progress(min(answered / max(total, 1), 1.0), text=f"Ερωτήσεις που απαντήθηκαν: {answered}")

    group = node.get("node_group")
    if group:
        st.markdown(f"<span class='chip chip-warn'>{GROUP_LABELS.get(group, group)}</span>", unsafe_allow_html=True)

    st.markdown(f"<div class='card'><div class='section-title'>Κόμβος {node_id}</div>"
                f"<div class='audit-q'>{node.get('question', '')}</div></div>", unsafe_allow_html=True)

    options = node.get("options", [])
    labels = [opt["label"] for opt in options]
    values = [opt["value"] for opt in options]
    default_answer = st.session_state.node_answers.get(node_id)
    try:
        index = values.index(default_answer) if default_answer in values else 0
    except ValueError:
        index = 0

    with st.form(f"node_{node_id}"):
        selected_label = st.radio("Απαντήστε:", labels, index=index)
        selected_index = labels.index(selected_label)
        next_spec = options[selected_index].get("next")

        c1, c2 = st.columns(2)
        if c1.form_submit_button("← Πίσω", use_container_width=True):
            if st.session_state.path:
                st.session_state.current_node = st.session_state.path.pop()
                st.rerun()
        if c2.form_submit_button("Επόμενο →", use_container_width=True, type="primary"):
            selected_value = values[selected_index]
            st.session_state.node_answers[node_id] = selected_value
            if not st.session_state.path or st.session_state.path[-1] != node_id:
                st.session_state.path.append(node_id)

            if attempt_tree_exit():
                return

            next_node = _resolve_next_spec(next_spec, st.session_state.node_answers)
            if isinstance(next_node, dict) and next_node.get("result"):
                st.session_state.result = engine._build_result(next_node)
                st.session_state.current_node = None
                st.rerun()
                return
            if isinstance(next_node, str):
                st.session_state.current_node = next_node
                st.rerun()
                return

            st.error("Δεν ήταν δυνατή η συνέχεια της ροής. Ελέγξτε τις απαντήσεις σας.")


# --------------------------------------------------------------------------- #
# Results
# --------------------------------------------------------------------------- #

def _chips(items: list[str], kind: str) -> str:
    return "".join(f"<span class='chip chip-{kind}'>{i}</span>" for i in items)


def step_results():
    result: ComplianceResult = st.session_state.result
    cfg = STATUS[result.result]
    summary = _generate_compliance_summary(result)

    # Hero result banner
    st.markdown(
        f"<div class='hero' style='background:{cfg['grad']}'>"
        f"<h2>{cfg['icon']} {cfg['label']}</h2>"
        f"<p>{result.reason}</p>"
        f"</div>",
        unsafe_allow_html=True,
    )

    # Narrative summary (replaces the old compliant/non-compliant/actions lists)
    st.markdown(
        f"<div class='card'><div class='section-title'>📋 Σύνοψη Συμμόρφωσης</div>"
        f"<div class='narrative'>{summary.generated_explanation}</div></div>",
        unsafe_allow_html=True,
    )

    # Compact visual chips
    chip_html = ""
    if summary.compliant_areas:
        chip_html += "<div class='section-title'>✅ Συμμορφώνεσαι</div>" + _chips(summary.compliant_areas, "ok")
    if summary.non_compliant_areas:
        chip_html += "<div class='section-title'>⛔ Δεν συμμορφώνεσαι</div>" + _chips(summary.non_compliant_areas, "bad")
    if summary.conditional_areas:
        chip_html += "<div class='section-title'>⚠️ Υπό προϋποθέσεις</div>" + _chips(summary.conditional_areas, "warn")
    if chip_html:
        st.markdown(f"<div class='card'>{chip_html}</div>", unsafe_allow_html=True)

    if result.articles:
        st.caption("Σχετικά άρθρα: " + " · ".join(result.articles))

    # RAG legal analysis
    if result.explanations:
        st.markdown("<div class='section-title'>📖 Νομική Ανάλυση (RAG)</div>", unsafe_allow_html=True)
        for expl in result.explanations:
            with st.expander(f"Κόμβος {expl.node_id}"):
                st.write(expl.text)
                if expl.sources:
                    st.markdown("**Παραπομπές και σκορ σχετικότητας:**")
                    for idx, s in enumerate(expl.sources):
                        confidence = expl.source_confidences[idx] if idx < len(expl.source_confidences) else None
                        st.markdown(f"- {s}" + (f" — **{confidence}%**" if confidence is not None else ""))
                else:
                    st.caption("Δεν βρέθηκαν παραπομπές για αυτόν τον κόμβο.")

    # Audit trail
    with st.expander("📋 Ιστορικό Αξιολόγησης (Audit Trail)"):
        for entry in result.audit_trail:
            node = engine.tree.get(entry.node_id, {})
            topic = _node_topic(node.get("question", entry.node_id))
            st.markdown(
                f"<div class='audit-row'><span class='pill chip-ok'>{entry.node_id}</span>"
                f"<span class='audit-q'>{topic}</span>"
                f"<span style='margin-left:auto;font-weight:600'>{_format_answer(entry.answer)}</span></div>",
                unsafe_allow_html=True,
            )
        st.caption(f"Report ID: `{result.report_id}`")

    if st.button("🔄 Νέα Αξιολόγηση", type="primary"):
        reset_assessment()
        st.rerun()


# --------------------------------------------------------------------------- #
# Layout
# --------------------------------------------------------------------------- #

with st.sidebar:
    st.markdown("### 🛡️ GDPR Checker")
    st.caption("Neuro-Symbolic AI · Decision Tree + RAG")
    st.divider()
    if rag_enabled:
        st.success(rag_message)
    else:
        st.info(rag_message)
    st.divider()
    if st.button("🔄 Επαναφορά", use_container_width=True):
        reset_assessment()
        st.rerun()

st.title("🛡️ GDPR Compliance Checker")
st.caption("Έλεγχος συμμόρφωσης δραστηριότητας επεξεργασίας με GDPR & ν.4624/2019")

if st.session_state.result is not None:
    step_results()
else:
    render_current_node()
