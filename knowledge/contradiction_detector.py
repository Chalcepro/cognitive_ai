from typing import List, Optional
from .knowledge_graph import KnowledgeGraph, Relationship
from core.reasoning_engine import ReasoningEngine

class ContradictionDetector:
    def __init__(self, kg: KnowledgeGraph):
        self.kg = kg
        self.reasoner = ReasoningEngine(kg)

    def detect_contradiction(self, new_rel: Relationship) -> Optional[Relationship]:
        """
        Check if new_rel contradicts any existing knowledge.
        Returns the existing relationship if a contradiction is found, else None.
        """
        # First, get directly conflicting facts (same subject, predicate, different object)
        existing = self.kg.get_relationships(new_rel.subject, new_rel.predicate)
        for rel in existing:
            if rel.object != new_rel.object and rel.weight > 0.7 and new_rel.weight > 0.7:
                return rel

        # Next, check if new_rel contradicts inherited knowledge (via reasoning)
        # For example, new_rel says "penguin cannot fly" but inheritance says "penguin can fly"
        inherited_value = self.reasoner.get_property(new_rel.subject, new_rel.predicate)
        if inherited_value is not None:
            # inherited_value is (object, weight, source_facts)
            if inherited_value[0] != new_rel.object and inherited_value[1] > 0.7 and new_rel.weight > 0.7:
                # Contradiction with inherited knowledge
                # We need to create an exception
                return Relationship(new_rel.subject, new_rel.predicate,
                                    inherited_value[0], inherited_value[1],
                                    source="inherited")
        return None

    def handle_contradiction(self, new_rel: Relationship, existing_rel: Relationship):
        """
        Resolve contradiction by creating an exception for the specific subject.
        """
        # For a direct contradiction, we keep the higher weight fact,
        # but also create an exception if the lower weight fact is specific.
        # In this design, we always create an exception for the new fact's subject
        # if it contradicts a general rule.
        if existing_rel.subject != new_rel.subject:
            # existing_rel is from inheritance (general rule)
            self.kg.set_exception(new_rel.subject, new_rel.predicate, new_rel.object)
            # Optionally, lower the weight of the general rule? Not now.
        else:
            # Direct contradiction: if new weight > existing, replace and create exception
            if new_rel.weight > existing_rel.weight:
                self.kg.remove_relationship(existing_rel)
                self.kg.add_relationship(new_rel)
                # If existing was a general class fact, create exception for subject
                # (but here both have same subject, so no need)
            else:
                # New fact is weaker, but still we might store it as low-confidence
                # with an exception? We'll just store it anyway with low weight.
                self.kg.add_relationship(new_rel)
                # Also mark as exception if it contradicts inheritance? Already handled above.