from typing import List, Tuple
from knowledge.knowledge_graph import KnowledgeGraph
from core.reasoning_engine import ReasoningEngine
from core.simulation_engine import SimulationEngine

class DecisionEngine:
    def __init__(self, kg: KnowledgeGraph):
        self.kg = kg
        self.reasoner = ReasoningEngine(kg)
        self.simulator = SimulationEngine(kg)

    def decide(self, situation_description: str) -> Tuple[str, float]:
        """
        Given a textual description of a situation, decide on the best action.
        Returns (action, confidence).
        """
        # In a real system, you'd parse the situation into facts.
        # For simplicity, we'll use a hardcoded set of rules based on keywords.
        situation = situation_description.lower()
        actions = []

        # Check for weapon
        if "gun" in situation or "weapon" in situation:
            # Look up danger of gun
            danger = self.reasoner.get_property("gun", "danger_level")
            if danger and danger[0] > 0.7:
                actions.append(("run", 0.9))
                actions.append(("surrender", 0.5))
            else:
                actions.append(("ignore", 0.2))

        # Check for fire
        if "fire" in situation or "burning" in situation:
            actions.append(("evacuate", 0.95))
            actions.append(("call_fire_department", 0.8))

        # Default action
        if not actions:
            actions.append(("no_action", 0.0))

        # Run simulations for top actions? Not implemented yet.
        # For now, return highest-scoring action
        return max(actions, key=lambda x: x[1])