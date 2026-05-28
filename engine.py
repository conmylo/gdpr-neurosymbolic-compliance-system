import uuid
import yaml
from models import ComplianceResult, AuditEntry


class DecisionTreeEngine:
    def __init__(self, yaml_path: str, rag: object | None = None):
        with open(yaml_path, encoding="utf-8") as f:
            self.tree: dict = yaml.safe_load(f)
        self.rag = rag

    def _to_dict(self, activity: dict | object) -> dict:
        if isinstance(activity, dict):
            return activity
        if hasattr(activity, "to_dict"):
            return activity.to_dict()
        try:
            return dict(activity)
        except Exception:
            return {}

    def evaluate(self, activity: dict | object) -> ComplianceResult:
        self._audit = []
        self._explanations = []
        return self._traverse(self._to_dict(activity), "E1", partial=False)

    def evaluate_deterministic(self, activity: dict | object) -> ComplianceResult | None:
        self._audit = []
        self._explanations = []
        return self._traverse(self._to_dict(activity), "E1", partial=True)

    def _traverse(self, data: dict, node_id: str, partial: bool = False):
        node = self.tree[node_id]

        if "result" in node:
            return self._build_result(node)

        answer = self._condition(node_id, data, partial=partial)
        if answer is None:
            return None

        option = self._find_option(node, answer)
        if option is None:
            return None

        self._audit.append(AuditEntry(
            node_id=node_id,
            question=node["question"],
            answer=option.get("label", str(answer)),
        ))

        for key, value in option.get("sets", {}).items():
            data[key] = value

        next_spec = option.get("next")
        next_node = self._resolve_next(next_spec, data)

        if isinstance(next_node, dict) and "result" in next_node:
            if self.rag and node.get("rag_trigger"):
                try:
                    self._explanations.append(self.rag.retrieve_and_generate(
                        query=node.get("rag_query", ""),
                        articles=node.get("articles", []),
                        node_id=node_id,
                    ))
                except Exception:
                    pass
            return self._build_result(next_node)

        if isinstance(next_node, str):
            return self._traverse(data, next_node, partial=partial)

        return None

    def _find_option(self, node: dict, answer_value):
        for option in node.get("options", []):
            if option.get("value") == answer_value:
                return option
        return None

    def _resolve_next(self, next_spec, data: dict):
        if isinstance(next_spec, str):
            return next_spec
        if isinstance(next_spec, dict):
            if "conditions" in next_spec:
                for condition in next_spec["conditions"]:
                    if "if_node" in condition and data.get(condition["if_node"]) == condition.get("equals"):
                        return condition.get("then")
                    if "else" in condition:
                        return condition.get("else")
            return next_spec
        return None

    def _condition(self, node_id: str, d: dict, partial: bool = False):
        if node_id not in d:
            return None
        return d[node_id]

    def _build_result(self, leaf: dict) -> ComplianceResult:
        return ComplianceResult(
            result=leaf["result"],
            reason=leaf["reason"],
            articles=leaf.get("articles", []),
            audit_trail=list(self._audit),
            explanations=list(self._explanations),
            report_id=str(uuid.uuid4()),
        )
