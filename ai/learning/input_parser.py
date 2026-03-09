import re
from knowledge.knowledge_graph import Relationship

class InputParser:
    """Converts natural language sentences into structured facts."""

    def parse(self, text: str) -> list:
        """
        Parse a sentence and return a list of Relationship objects.
        Supports simple patterns. Returns empty list if parsing fails.
        """
        text = text.strip().lower()
        results = []

        # Pattern: "X is a Y" -> type relationship
        m = re.match(r'(.+?) is a (.+?)\.?$', text)
        if m:
            subj, obj = m.groups()
            results.append(Relationship(subj, "type", obj, 1.0))
            return results

        # Pattern: "X can Y" -> can_Y = True
        m = re.match(r'(.+?) can (.+?)\.?$', text)
        if m:
            subj, action = m.groups()
            results.append(Relationship(subj, f"can_{action}", True, 1.0))
            return results

        # Pattern: "X cannot Y" -> can_Y = False
        m = re.match(r'(.+?) cannot (.+?)\.?$', text)
        if m:
            subj, action = m.groups()
            results.append(Relationship(subj, f"can_{action}", False, 1.0))
            return results

        # Pattern: "All X are Y" -> class-level fact: X -> type? Actually "all X are Y" means X is a subclass of Y?
        m = re.match(r'all (.+?) are (.+?)\.?$', text)
        if m:
            subj, obj = m.groups()
            # This could be interpreted as "X is a subclass of Y"
            results.append(Relationship(subj, "type", obj, 0.9))  # weight lower because it's a generalization
            return results

        # Pattern: "X has property Y" -> property: Y
        m = re.match(r'(.+?) has (.+?)\.?$', text)
        if m:
            subj, prop = m.groups()
            results.append(Relationship(subj, "has", prop, 1.0))
            return results

        # Add more patterns as needed
        # If no pattern matches, attempt with spaCy (if available)
        try:
            import spacy
            nlp = spacy.load("en_core_web_sm")
            doc = nlp(text)
            # Simple extraction: find subject, verb, object
            subject = None
            verb = None
            obj = None
            for token in doc:
                if token.dep_ in ("nsubj", "nsubjpass") and not subject:
                    subject = token.text
                if token.dep_ == "ROOT" and token.pos_ == "VERB":
                    verb = token.text
                if token.dep_ in ("dobj", "attr", "prep") and not obj:
                    obj = token.text
            if subject and verb and obj:
                # Map verb to predicate
                if verb == "be" or verb == "is" or verb == "are":
                    predicate = "type"
                elif verb == "can":
                    predicate = f"can_{obj}"
                else:
                    predicate = verb
                results.append(Relationship(subject, predicate, obj, 1.0))
                return results
        except ImportError:
            pass

        return results