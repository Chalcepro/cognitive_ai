import re
from typing import Optional
from core.reasoning_engine import ReasoningEngine
from knowledge.knowledge_graph import KnowledgeGraph

class QuestionAnswerer:
    def __init__(self, kg: KnowledgeGraph):
        self.kg = kg
        self.reasoner = ReasoningEngine(kg)

    def _normalize(self, text: str) -> str:
        if not isinstance(text, str):
            return text
        text = text.strip().lower()
        return re.sub(r'^(a |an |the )', '', text).strip()

    def _lemma(self, word) -> str:
        """Strip WordNet sense tags (bird.n.01 -> bird) for comparison/display."""
        if not isinstance(word, str):
            return str(word)
        word = self._normalize(word)
        if re.match(r'^.+\.[a-z]\.\d+$', word):
            return word.split('.')[0]
        return word

    def _terms_match(self, stored, asked) -> bool:
        if stored == asked:
            return True
        return self._lemma(stored) == self._lemma(asked)

    def answer(self, question: str) -> str:
        q = question.lower().strip().rstrip('?')
        if not q:
            return "Please ask a question."

        handlers = [
            self._handle_can,
            self._handle_is_a,
            self._handle_where_live,
            self._handle_what_eat,
            self._handle_what_causes,
            self._handle_does_have,
            self._handle_what_is,
            self._handle_numeric_property,
            self._handle_numeric_comparison,
        ]
        for handler in handlers:
            ans = handler(q)
            if ans is not None:
                return ans

        return "I don't understand the question. Try: 'Can a penguin swim?', 'Is a penguin a bird?', 'Where does a penguin live?', 'What causes heat?', 'Does a penguin have feathers?', 'What is a penguin?', 'What is the prosper rate of USA?', 'Does USA have a higher prosper rate than Canada?'"

    def _handle_can(self, q: str) -> Optional[str]:
        m = re.match(r'can (?:a |an |the )?(\w+)(?: (?:do|perform|execute))? (\w+)', q)
        if m:
            subject, action = m.groups()
            subject = self._normalize(subject)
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
        m = re.match(r'is (?:a |an |the )?(\w+) (?:a |an )?(\w+)', q)
        if m:
            subject, class_name = m.groups()
            subject = self._normalize(subject)
            class_name = self._normalize(class_name)
            result = self.reasoner.get_property(subject, "type")
            if result is not None:
                obj, conf = result[0], result[1]
                if self._terms_match(str(obj), class_name):
                    return f"Yes, {subject} is a {class_name}."
                else:
                    display = self._lemma(str(obj))
                    return f"No, {subject} is a {display}, not a {class_name}."
            else:
                return f"I don't know what {subject} is."
        return None

    def _handle_where_live(self, q: str) -> Optional[str]:
        m = re.match(r'where (?:does |do |can )?(?:a |an |the )?(\w+) (?:live|be found|inhabit)', q)
        if m:
            subject = m.group(1)
            subject = self._normalize(subject)
            result = self.reasoner.get_property(subject, "lives_in")
            if result is not None:
                loc, conf = result[0], result[1]
                return f"{subject} lives in {loc}."
            else:
                return f"I don't know where {subject} lives."
        return None

    def _handle_what_eat(self, q: str) -> Optional[str]:
        m = re.match(r'what (?:does |do )?(?:a |an |the )?(\w+) eat', q)
        if m:
            subject = m.group(1)
            subject = self._normalize(subject)
            for pred in ["eats", "diet", "food"]:
                result = self.reasoner.get_property(subject, pred)
                if result is not None:
                    food, conf = result[0], result[1]
                    return f"{subject} eats {food}."
            return f"I don't know what {subject} eats."
        return None

    def _handle_what_causes(self, q: str) -> Optional[str]:
        m = re.match(r'what causes (\w+)', q)
        if m:
            effect = m.group(1)
            effect = self._normalize(effect)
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
        m = re.match(r'does (?:a |an |the )?(\w+) have (\w+)', q)
        if m:
            subject, attr = m.groups()
            subject = self._normalize(subject)
            attr = self._normalize(attr)
            result = self.reasoner.get_property(subject, "has")
            if result is not None:
                obj, conf = result[0], result[1]
                if self._terms_match(str(obj), attr):
                    return f"Yes, {subject} has {attr}."
                else:
                    display = self._lemma(str(obj))
                    return f"No, {subject} has {display}, not {attr}."
            else:
                return f"I don't know if {subject} has {attr}."
        return None

    def _handle_what_is(self, q: str) -> Optional[str]:
        m = re.match(r'what is (?:a |an |the )?(\w+)', q)
        if m:
            subject = m.group(1)
            subject = self._normalize(subject)
            rels = self.kg.get_relationships(subject)
            if not rels:
                return f"I don't know anything about {subject}."
            lines = [f"{subject}:"]
            for r in rels:
                obj = self._lemma(str(r.object)) if isinstance(r.object, str) else r.object
                lines.append(f"  {r.predicate}: {obj} (conf: {r.weight:.2f})")
            return "\n".join(lines)
        return None

    def _handle_numeric_property(self, q: str) -> Optional[str]:
        # what is the prosper rate of X
        m = re.match(r'what (?:is|are) the ([\w\s]+) (?:of|for) (.+)', q)
        if m:
            pred, subj = m.groups()
            subj = self._normalize(subj)
            pred = self._normalize(pred)
            result = self.reasoner.get_property(subj, pred)
            if result:
                val, conf = result[0], result[1]
                return f"The {pred} of {subj} is {val}."
            return f"I don't know the {pred} of {subj}."
        return None

    def _handle_numeric_comparison(self, q: str) -> Optional[str]:
        # does X have a higher Y than Z
        m = re.match(r'does (.+) have a higher ([\w\s]+) than (.+)', q)
        if m:
            subj_a, pred, subj_b = m.groups()
            subj_a = self._normalize(subj_a)
            subj_b = self._normalize(subj_b)
            pred = self._normalize(pred)
            comp = self.reasoner.compare_numeric(subj_a, subj_b, pred)
            if comp:
                return comp
            return f"I don't have enough data to compare {subj_a} and {subj_b} on {pred}."
        return None