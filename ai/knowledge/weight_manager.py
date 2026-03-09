from .knowledge_graph import Relationship

class WeightManager:
    """Handles confidence weighting and fact updates."""

    @staticmethod
    def should_update(new_weight: float, existing_weight: float,
                      threshold: float = 0.2) -> bool:
        """Determine if new fact should replace existing based on weight."""
        if new_weight > existing_weight + threshold:
            return True
        return False

    @staticmethod
    def merge_facts(existing: Relationship, new: Relationship) -> Relationship:
        """Merge two facts (e.g., average weights, keep both)."""
        # Simple: keep the one with higher weight
        if new.weight > existing.weight:
            return new
        else:
            return existing