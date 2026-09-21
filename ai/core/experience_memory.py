from datetime import datetime
from typing import List, Dict, Any

class Experience:
    def __init__(self, situation: str, action: str, outcome: str, reward: float, timestamp: str = None):
        self.situation = situation
        self.action = action
        self.outcome = outcome
        self.reward = reward
        self.timestamp = timestamp or datetime.now().isoformat()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "situation": self.situation,
            "action": self.action,
            "outcome": self.outcome,
            "reward": self.reward,
            "timestamp": self.timestamp
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Experience":
        return cls(
            situation=data["situation"],
            action=data["action"],
            outcome=data["outcome"],
            reward=data["reward"],
            timestamp=data.get("timestamp")
        )

    def __repr__(self):
        return f"Exp(situation={self.situation}, action={self.action}, reward={self.reward})"


class ExperienceMemory:
    def __init__(self):
        self.experiences: List[Experience] = []

    def add_experience(self, situation: str, action: str, outcome: str, reward: float):
        exp = Experience(situation, action, outcome, reward)
        self.experiences.append(exp)
        return exp

    def find_similar(self, situation: str) -> List[Experience]:
        return [exp for exp in self.experiences if exp.situation == situation]

    def get_action_score(self, situation: str, action: str) -> float:
        total = 0.0
        for exp in self.find_similar(situation):
            if exp.action == action:
                total += exp.reward
        return total

    def to_dict(self) -> Dict[str, Any]:
        return {
            "experiences": [exp.to_dict() for exp in self.experiences]
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ExperienceMemory":
        mem = cls()
        for exp_data in data.get("experiences", []):
            mem.experiences.append(Experience.from_dict(exp_data))
        return mem