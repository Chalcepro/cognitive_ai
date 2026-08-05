from typing import Optional
from knowledge.knowledge_graph import KnowledgeGraph, Relationship
from core.reasoning_engine import ReasoningEngine

class ContradictionDetector:
    def __init__(self, kg: KnowledgeGraph):
        self.kg = kg
        self.reasoner = ReasoningEngine(kg)

    def detect_contradiction(self, new_rel: Relationship) -> Optional[Relationship]:
        existing = self.kg.get_relationships(new_rel.subject, new_rel.predicate)
        for rel in existing:
            if rel.object != new_rel.object and rel.weight > 0.7 and new_rel.weight > 0.7:
                return rel

        inherited_value = self.reasoner.get_property(new_rel.subject, new_rel.predicate)
        if inherited_value is not None:
            if inherited_value[0] != new_rel.object and inherited_value[1] > 0.7 and new_rel.weight > 0.7:
                return Relationship(new_rel.subject, new_rel.predicate,
                                    inherited_value[0], inherited_value[1],
                                    source="inherited")
        return None

    def handle_contradiction(self, new_rel: Relationship, existing_rel: Relationship):
        if existing_rel.subject != new_rel.subject:
            self.kg.set_exception(new_rel.subject, new_rel.predicate, new_rel.object)
        else:
            if new_rel.weight > existing_rel.weight:
                self.kg.remove_relationship(existing_rel)
                self.kg.add_relationship(new_rel)
            else:
                self.kg.add_relationship(new_rel)