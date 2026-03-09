from knowledge.knowledge_graph import KnowledgeGraph, Relationship
from knowledge.weight_manager import WeightManager
from knowledge.contradiction_detector import ContradictionDetector
from core.reasoning_engine import ReasoningEngine
from learning.input_parser import InputParser

class LearningInterface:
    def __init__(self, kg: KnowledgeGraph):
        self.kg = kg
        self.parser = InputParser()
        self.weight_mgr = WeightManager()
        self.contradiction_detector = ContradictionDetector(kg)
        self.reasoner = ReasoningEngine(kg)

    def process_input(self, text: str, source: str = "user") -> list:
        """
        Accept a natural language sentence, parse it into facts,
        resolve contradictions, and add to knowledge graph.
        Returns list of added relationships.
        """
        rels = self.parser.parse(text)
        added = []
        for rel in rels:
            rel.source = source
            # Check for contradiction
            conflict = self.contradiction_detector.detect_contradiction(rel)
            if conflict:
                self.contradiction_detector.handle_contradiction(rel, conflict)
                # After handling, we might have added the fact or not
                # Check if it's in kg now
                existing = self.kg.get_relationships(rel.subject, rel.predicate)
                if rel in existing or any(r.object == rel.object and r.weight == rel.weight for r in existing):
                    added.append(rel)
            else:
                # No contradiction, add directly
                # But check if we should update existing fact
                existing = self.kg.get_relationships(rel.subject, rel.predicate)
                if existing:
                    # There might be multiple facts with same subject/predicate (different objects)
                    # For now, we'll just add, but we could also update based on weight
                    # We'll keep all, but mark lower weight as less confident
                    pass
                self.kg.add_relationship(rel)
                added.append(rel)
        # After adding, run inference to derive new facts
        inferred = self.reasoner.infer_new_facts()
        for inf in inferred:
            # Check contradictions again? Probably not needed, but safe.
            self.kg.add_relationship(inf)
            added.append(inf)
        return added