from typing import List

from models import LegalExplanation
import config
from rag.prompts import LEGAL_SYSTEM_PROMPT, LEGAL_HUMAN_PROMPT


class RAGPipeline:
    def __init__(self):
        from sentence_transformers import SentenceTransformer
        try:
            import chromadb
            from langchain_openai import ChatOpenAI
            from langchain.prompts import ChatPromptTemplate
        except Exception:
            chromadb = None
            ChatOpenAI = None
            ChatPromptTemplate = None

        self.embedder = SentenceTransformer(config.EMBEDDING_MODEL)

        if chromadb is not None:
            from chromadb.config import Settings
            client = chromadb.PersistentClient(
                path=config.CHROMA_PERSIST_DIR,
                settings=Settings(anonymized_telemetry=False),
            )
            try:
                self.collection = client.get_collection(config.CHROMA_COLLECTION)
            except Exception:
                self.collection = client.get_or_create_collection(name=config.CHROMA_COLLECTION)
        else:
            self.collection = None

        if ChatOpenAI is not None and ChatPromptTemplate is not None:
            llm = ChatOpenAI(
                model=config.OPENAI_MODEL,
                temperature=config.OPENAI_TEMPERATURE,
                api_key=config.OPENAI_API_KEY,
            )
            prompt = ChatPromptTemplate.from_messages([
                ("system", LEGAL_SYSTEM_PROMPT),
                ("human",  LEGAL_HUMAN_PROMPT),
            ])
            self.chain = prompt | llm
        else:
            self.chain = None

        self.enabled = self.chain is not None and self.collection is not None

    def retrieve(self, query: str, node_id: str, k: int | None = None):
        """Retrieve node-relevant chunks for a query (no LLM call).

        Returns (docs, metas, distances). Two things make this robust:

        1. Node filtering happens INSIDE the query (Chroma `where`), so ranking is
           done only among node-relevant chunks rather than the whole corpus.
        2. Primary legislation (GDPR / Law 4624) and EDPB guidance are fetched in
           parallel and balanced. The legislation is Greek while queries/guidance
           are often English; without balancing, same-language guidance crowds the
           Greek articles out of the top-k. We reserve roughly half the slots for
           legislation so the legally-primary sources always surface.
        """
        if self.collection is None:
            return [], [], []
        k = k or config.RETRIEVAL_K
        vector = self.embedder.encode([query])[0].tolist()
        node_f = {f"node_{node_id}": True}

        def _q(where, n):
            r = self.collection.query(
                query_embeddings=[vector], n_results=n, where=where,
                include=["documents", "metadatas", "distances"],
            )
            return list(zip(
                r.get("documents", [[]])[0],
                r.get("metadatas", [[]])[0],
                r.get("distances", [[]])[0],
            ))

        legislation = _q({"$and": [node_f, {"doc_type": {"$in": ["gdpr", "greek_law"]}}]}, k)
        guidance = _q({"$and": [node_f, {"doc_type": "guidance"}]}, k)

        chosen, seen = [], set()

        def _take(pool, limit):
            for doc, meta, dist in pool:
                if limit <= 0:
                    break
                key = (meta.get("source_file"), meta.get("article"), meta.get("paragraph"), doc[:50])
                if key in seen:
                    continue
                seen.add(key)
                chosen.append((doc, meta, dist))
                limit -= 1

        if legislation and guidance:
            _take(legislation, (k + 1) // 2)
            _take(guidance, k - len(chosen))
            _take(legislation, k - len(chosen))   # backfill if guidance was short
        elif legislation:
            _take(legislation, k)
        else:
            _take(guidance, k)

        chosen.sort(key=lambda x: x[2])
        chosen = chosen[:k]
        return [c[0] for c in chosen], [c[1] for c in chosen], [c[2] for c in chosen]

    def retrieve_and_generate(self, query: str, articles: List[str], node_id: str) -> LegalExplanation:
        if self.collection is None or self.chain is None:
            return LegalExplanation(node_id=node_id, text="RAG unavailable", articles=articles, sources=[], source_confidences=[])

        docs, metas, distances = self.retrieve(query, node_id)

        parts, sources, confidences = [], [], []

        for doc, meta, dist in zip(docs, metas, distances):
            source_label = meta.get("source", "Unknown source")
            source_file = meta.get("source_file")
            if source_file:
                source_label = f"{source_label} ({source_file})"
            article = meta.get("article")
            if article:
                paragraph = meta.get("paragraph")
                loc = f"Άρθρο {article}" + (f" παρ. {paragraph}" if paragraph else "")
                citation = f"Source: {source_label}, {loc}"
            else:
                breadcrumb = meta.get("breadcrumb")
                citation = f"Source: {source_label}" + (f" — {breadcrumb}" if breadcrumb else "")
            parts.append(f"{citation}:\n{doc}")
            sources.append(citation)
            score = 1.0 - min(max(float(dist), 0.0), 1.0)
            confidences.append(round(score * 100.0, 1))

        context = "\n\n---\n\n".join(parts)

        text = ""
        try:
            res = self.chain.invoke({"context": context, "query": query})
            if hasattr(res, "content"):
                text = getattr(res, "content")
            elif isinstance(res, dict) and "content" in res:
                text = res.get("content")
            elif isinstance(res, str):
                text = res
            elif hasattr(res, "generations"):
                gens = getattr(res, "generations")
                try:
                    text = gens[0][0].text
                except Exception:
                    text = str(res)
            else:
                text = str(res)
        except Exception as e:
            text = f"(RAG generation failed: {type(e).__name__})"

        if not text or not text.strip() or text.startswith("(RAG generation failed"):
            if sources:
                art_label = ", ".join(articles) if articles else "relevant articles"
                first_src = sources[0]
                text = (
                    f"Τα παρεχόμενα αποσπάσματα ({art_label}) δείχνουν ότι τα σχετικά άρθρα και παράγραφοι\n"
                    f"υποστηρίζουν τα προβαλλόμενα σημεία του κόμβου {node_id}. Συμβουλή: ανατρέξτε ειδικότερα σε {first_src}."
                )
            else:
                text = "Δεν υπήρξαν ευρήματα ή η RAG δημιουργία απέτυχε — δεν είναι διαθέσιμη αναλυτική εξήγηση."

        return LegalExplanation(
            node_id=node_id,
            text=text,
            articles=articles,
            sources=sources,
            source_confidences=confidences,
        )
