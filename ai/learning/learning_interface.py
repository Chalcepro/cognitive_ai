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

    def process_input(self, text: str, source: str = "user", run_inference: bool = True) -> list:
        rels = self.parser.parse(text)
        added = []
        for rel in rels:
            rel.source = source
            conflict = self.contradiction_detector.detect_contradiction(rel)
            if conflict:
                self.contradiction_detector.handle_contradiction(rel, conflict)
                existing = self.kg.get_relationships(rel.subject, rel.predicate)
                if rel in existing or any(r.object == rel.object and r.weight == rel.weight for r in existing):
                    added.append(rel)
            else:
                self.kg.add_relationship(rel)
                added.append(rel)
        if run_inference:
            inferred = self.reasoner.infer_new_facts()
            for inf in inferred:
                self.kg.add_relationship(inf)
                added.append(inf)
        return added