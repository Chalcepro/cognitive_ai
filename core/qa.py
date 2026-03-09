import re
from typing import Optional
from .reasoning_engine import ReasoningEngine
from ..knowledge.knowledge_graph import KnowledgeGraph

class QuestionAnswerer:
    def __init__(self, kg: KnowledgeGraph):
        self.kg = kg
        self.reasoner = ReasoningEngine(kg)

    def answer(self, question: str) -> str:
        """Main entry point – parse question and return answer string."""
        q = question.lower().strip().rstrip('?')
        if not q:
            return "Please ask a question."

        # Try each handler in order
        handlers = [
            self._handle_can,
            self._handle_is_a,
            self._handle_where_live,
            self._handle_what_eat,
            self._handle_what_causes,
            self._handle_does_have,
            self._handle_what_is,
        ]
        for handler in handlers:
            ans = handler(q)
            if ans is not None:
                return ans

        return "I don't understand the question. Try: 'Can a penguin swim?', 'Is a penguin a bird?', 'Where does a penguin live?', 'What causes heat?', 'Does a penguin have feathers?', 'What is a penguin?'"

    # --- Handlers for specific question types ---

    def _handle_can(self, q: str) -> Optional[str]:
        # Pattern: "can X Y" or "can X do Y" e.g., "can a penguin swim"
        m = re.match(r'can (?:a |an |the )?(\w+)(?: (?:do|perform|execute))? (\w+)', q)
        if m:
            subject, action = m.groups()
            pred = f"can_{action}"
            result = self.reasoner.get_property(subject, pred)
            if result is not None:
                obj, conf = result[0], result[1]
                if isinstance(obj, bool):
                    return f"{'Yes' if obj else 'No'}, {subject} can{'' if obj else 'not'} {action}."
                else:
                    return f"{subject} can {action}: {obj} (confidence: {conf:.2f})"
            else:
                return f"I don't know if {subject} can {action}."
        return None

    def _handle_is_a(self, q: str) -> Optional[str]:
        # Pattern: "is X a Y" e.g., "is a penguin a bird"
        m = re.match(r'is (?:a |an |the )?(\w+) (?:a |an )?(\w+)', q)
        if m:
            subject, class_name = m.groups()
            result = self.reasoner.get_property(subject, "type")
            if result is not None:
                obj, conf = result[0], result[1]
                if obj == class_name:
                    return f"Yes, {subject} is a {class_name}."
                else:
                    return f"No, {subject} is a {obj}, not a {class_name}."
            else:
                return f"I don't know what {subject} is."
        return None

    def _handle_where_live(self, q: str) -> Optional[str]:
        # Pattern: "where does X live" or "where do X live" or "where can X be found"
        m = re.match(r'where (?:does |do |can )?(?:a |an |the )?(\w+) (?:live|be found|inhabit)', q)
        if m:
            subject = m.group(1)
            result = self.reasoner.get_property(subject, "lives_in")
            if result is not None:
                loc, conf = result[0], result[1]
                return f"{subject} lives in {loc}."
            else:
                return f"I don't know where {subject} lives."
        return None

    def _handle_what_eat(self, q: str) -> Optional[str]:
        # Pattern: "what does X eat" or "what do X eat"
        m = re.match(r'what (?:does |do )?(?:a |an |the )?(\w+) eat', q)
        if m:
            subject = m.group(1)
            for pred in ["eats", "diet", "food"]:
                result = self.reasoner.get_property(subject, pred)
                if result is not None:
                    food, conf = result[0], result[1]
                    return f"{subject} eats {food}."
            return f"I don't know what {subject} eats."
        return None

    def _handle_what_causes(self, q: str) -> Optional[str]:
        # Pattern: "what causes Y" e.g., "what causes heat"
        m = re.match(r'what causes (\w+)', q)
        if m:
            effect = m.group(1)
            causes = []
            for rel in self.kg.relationships:
                if rel.predicate == "causes" and rel.object == effect:
                    causes.append(rel.subject)
            if causes:
                return f"{effect} is caused by {', '.join(causes)}."
            else:
                return f"I don't know what causes {effect}."
        return None

    def _handle_does_have(self, q: str) -> Optional[str]:
        # Pattern: "does X have Y" e.g., "does a penguin have feathers"
        m = re.match(r'does (?:a |an |the )?(\w+) have (\w+)', q)
        if m:
            subject, attr = m.groups()
            result = self.reasoner.get_property(subject, "has")
            if result is not None:
                obj, conf = result[0], result[1]
                if obj == attr:
                    return f"Yes, {subject} has {attr}."
                else:
                    return f"No, {subject} has {obj}, not {attr}."
            else:
                return f"I don't know if {subject} has {attr}."
        return None

    def _handle_what_is(self, q: str) -> Optional[str]:
        # Pattern: "what is X" – list all facts about X
        m = re.match(r'what is (?:a |an |the )?(\w+)', q)
        if m:
            subject = m.group(1)
            rels = self.kg.get_relationships(subject)
            if not rels:
                return f"I don't know anything about {subject}."
            lines = [f"{subject}:"]
            for r in rels:
                lines.append(f"  {r.predicate}: {r.object} (conf: {r.weight:.2f})")
            return "\n".join(lines)
        return None