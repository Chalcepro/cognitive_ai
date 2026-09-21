from typing import Optional, Tuple, Any, List
from knowledge.knowledge_graph import KnowledgeGraph, Relationship

class ReasoningEngine:
    def __init__(self, kg: KnowledgeGraph):
        self.kg = kg

    def get_all_parent_classes(self, node_name: str, visited=None) -> set:
        if visited is None:
            visited = set()
        if node_name in visited:
            return set()
        visited.add(node_name)
        parents = set()
        for rel in self.kg.get_relationships(node_name, "type"):
            if isinstance(rel.object, str):
                parents.add(rel.object)
                parents.update(self.get_all_parent_classes(rel.object, visited))
        return parents

    def get_property(self, subject: str, predicate: str, visited=None) -> Optional[Tuple[Any, float, List[Relationship]]]:
        if visited is None:
            visited = set()
        if subject in visited:
            return None
        visited.add(subject)
        
        exc_obj = self.kg.get_exception(subject, predicate)
        if exc_obj is not None:
            return exc_obj, 1.0, []

        direct = self.kg.get_relationships(subject, predicate)
        if direct:
            best = max(direct, key=lambda r: r.weight)
            return best.object, best.weight, [best]

        if subject in self.kg.nodes and self.kg.nodes[subject].node_type == "entity":
            parents = self.get_all_parent_classes(subject)
            candidates = []
            for parent in parents:
                parent_val = self.get_property(parent, predicate, visited)
                if parent_val:
                    obj, w, src = parent_val
                    candidates.append((obj, w * 0.95, src))
            if candidates:
                best = max(candidates, key=lambda x: x[1])
                return best[0], best[1], best[2]
        return None

    def infer_new_facts(self) -> List[Relationship]:
        new_facts = []
        for node_name, node in self.kg.nodes.items():
            if node.node_type == "entity":
                classes = [rel.object for rel in self.kg.get_relationships(node_name, "type")
                           if isinstance(rel.object, str)]
                for cls in classes:
                    cls_rels = self.kg.get_relationships(cls)
                    for rel in cls_rels:
                        if rel.predicate == "type":
                            continue
                        if self.get_property(node_name, rel.predicate) is not None:
                            continue
                        if self.kg.get_exception(node_name, rel.predicate) is not None:
                            continue
                        new_rel = Relationship(
                            subject=node_name,
                            predicate=rel.predicate,
                            object=rel.object,
                            weight=rel.weight * 0.95,
                            source="inference"
                        )
                        new_rel.derived = True
                        new_rel.parent_facts.append(str(rel))
                        new_facts.append(new_rel)
        return new_facts

    # New methods for numeric reasoning
    def get_numeric_property(self, subject: str, predicate: str) -> Optional[float]:
        result = self.get_property(subject, predicate)
        if result:
            val, conf, _ = result
            try:
                return float(val)
            except (ValueError, TypeError):
                return None
        return None

    def compare_numeric(self, subject_a: str, subject_b: str, predicate: str) -> Optional[str]:
        val_a = self.get_numeric_property(subject_a, predicate)
        val_b = self.get_numeric_property(subject_b, predicate)
        if val_a is None or val_b is None:
            return None
        if val_a > val_b:
            return f"{subject_a} has higher {predicate} than {subject_b}"
        elif val_a < val_b:
            return f"{subject_a} has lower {predicate} than {subject_b}"
        else:
            return f"{subject_a} and {subject_b} have the same {predicate}"