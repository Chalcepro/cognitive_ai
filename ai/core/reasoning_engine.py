from typing import Optional, Tuple, Any, List
from knowledge.knowledge_graph import KnowledgeGraph, Relationship

class ReasoningEngine:
    def __init__(self, kg: KnowledgeGraph):
        self.kg = kg

    def get_all_parent_classes(self, node_name: str, visited=None) -> set:
        """Return all parent classes of a given node (class or entity)."""
        if visited is None:
            visited = set()
        if node_name in visited:
            return set()
        visited.add(node_name)
        parents = set()
        # Find all "type" relationships where node_name is subject
        for rel in self.kg.get_relationships(node_name, "type"):
            if isinstance(rel.object, str):
                parents.add(rel.object)
                parents.update(self.get_all_parent_classes(rel.object, visited))
        return parents

    def get_property(self, subject: str, predicate: str) -> Optional[Tuple[Any, float, List[Relationship]]]:
        """
        Retrieve the most confident value for a subject-predicate pair,
        considering direct facts, exceptions, and inheritance.
        Returns (object, weight, source_facts) or None.
        """
        # 1. Check exceptions first
        exc_obj = self.kg.get_exception(subject, predicate)
        if exc_obj is not None:
            # Find the fact that caused this exception (maybe stored separately)
            # For simplicity, we'll return with weight 1.0 (assuming exception is authoritative)
            return exc_obj, 1.0, []

        # 2. Direct facts
        direct = self.kg.get_relationships(subject, predicate)
        if direct:
            # Return highest weighted
            best = max(direct, key=lambda r: r.weight)
            return best.object, best.weight, [best]

        # 3. Inheritance: if subject is an entity, check its classes
        if subject in self.kg.nodes and self.kg.nodes[subject].node_type == "entity":
            parents = self.get_all_parent_classes(subject)
            # Collect all relevant facts from parents (with decay)
            candidates = []
            for parent in parents:
                # Recursively get property from parent (but avoid infinite recursion)
                parent_val = self.get_property(parent, predicate)
                if parent_val:
                    obj, w, src = parent_val
                    # Apply decay factor (e.g., 0.9 per step)
                    # For simplicity, we'll just use parent's weight
                    candidates.append((obj, w * 0.95, src))
            if candidates:
                # Return highest weighted
                best = max(candidates, key=lambda x: x[1])
                return best[0], best[1], best[2]
        return None

    def infer_new_facts(self) -> List[Relationship]:
        """
        Run forward chaining to derive new facts via inheritance.
        Returns list of newly inferred facts (not yet added to KG).
        """
        new_facts = []
        # For each entity, for each of its classes, inherit properties not already present
        for node_name, node in self.kg.nodes.items():
            if node.node_type == "entity":
                # Get all classes
                classes = [rel.object for rel in self.kg.get_relationships(node_name, "type")
                           if isinstance(rel.object, str)]
                for cls in classes:
                    # Get all facts about this class (and its parents)
                    # We'll use get_property for each predicate? Inefficient.
                    # Instead, collect all relationships where subject is class
                    cls_rels = self.kg.get_relationships(cls)
                    for rel in cls_rels:
                        if rel.predicate == "type":
                            continue  # skip type relations
                        # Check if entity already has this predicate (direct or exception)
                        if self.get_property(node_name, rel.predicate) is not None:
                            continue
                        # Check exception
                        if self.kg.get_exception(node_name, rel.predicate) is not None:
                            continue
                        # Create new inferred fact with decayed weight
                        new_rel = Relationship(
                            subject=node_name,
                            predicate=rel.predicate,
                            object=rel.object,
                            weight=rel.weight * 0.95,
                            source="inference"
                        )
                        new_rel.derived = True
                        new_rel.parent_facts.append(str(rel))  # crude ID, but ok
                        new_facts.append(new_rel)
        return new_facts