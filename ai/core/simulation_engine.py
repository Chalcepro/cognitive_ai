import random
from knowledge.knowledge_graph import KnowledgeGraph
from core.reasoning_engine import ReasoningEngine

class SimulationEngine:
    def __init__(self, kg: KnowledgeGraph):
        self.kg = kg
        self.reasoner = ReasoningEngine(kg)

    def simulate(self, action: str, initial_facts: list) -> float:
        # Placeholder: return random score
        return random.random()