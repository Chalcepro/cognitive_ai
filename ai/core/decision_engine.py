from knowledge.knowledge_graph import KnowledgeGraph
from core.reasoning_engine import ReasoningEngine
from core.simulation_engine import SimulationEngine
from core.experience_memory import ExperienceMemory

class DecisionEngine:
    def __init__(self, kg: KnowledgeGraph, memory: ExperienceMemory):
        self.kg = kg
        self.memory = memory
        self.reasoner = ReasoningEngine(kg)
        self.simulator = SimulationEngine(kg)

    def decide(self, situation_description: str) -> tuple:
        situation = situation_description.lower()
        candidates = self._get_candidate_actions(situation)

        if not candidates:
            candidates = [("no_action", 0.0)]

        for i, (action, base_score) in enumerate(candidates):
            exp_score = self.memory.get_action_score(situation, action)
            total_score = base_score + exp_score
            candidates[i] = (action, total_score)

        return max(candidates, key=lambda x: x[1])

    def _get_candidate_actions(self, situation: str) -> list:
        actions = []
        if "gun" in situation or "weapon" in situation:
            danger = self.reasoner.get_property("gun", "danger_level")
            if danger and danger[0] > 0.7:
                actions.append(("run", 0.9))
                actions.append(("surrender", 0.5))
            else:
                actions.append(("ignore", 0.2))
        if "fire" in situation or "burning" in situation:
            actions.append(("evacuate", 0.95))
            actions.append(("call_fire_department", 0.8))
        return actions