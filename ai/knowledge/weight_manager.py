from knowledge.knowledge_graph import Relationship

class WeightManager:
    @staticmethod
    def should_update(new_weight: float, existing_weight: float, threshold: float = 0.2) -> bool:
        return new_weight > existing_weight + threshold

    @staticmethod
    def merge_facts(existing: Relationship, new: Relationship) -> Relationship:
        if new.weight > existing.weight:
            return new
        else:
            return existing