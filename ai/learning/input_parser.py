import re
import spacy
from nltk.corpus import wordnet as wn
from knowledge.knowledge_graph import Relationship

class InputParser:
    def __init__(self):
        try:
            self.nlp = spacy.load("en_core_web_sm")
        except:
            self.nlp = None
        try:
            wn.ensure_loaded()
            self.use_wordnet = True
        except:
            self.use_wordnet = False

    def _normalize(self, text: str) -> str:
        text = text.strip().lower()
        return re.sub(r'^(a |an |the )', '', text).strip()

    def _get_word_sense(self, word, pos_tag=None):
        if not self.use_wordnet or not word:
            return word
        # Map to WordNet POS
        pos_map = {'NOUN': wn.NOUN, 'VERB': wn.VERB, 'ADJ': wn.ADJ, 'ADV': wn.ADV}
        wn_pos = pos_map.get(pos_tag, wn.NOUN) if pos_tag else wn.NOUN
        synsets = wn.synsets(word, pos=wn_pos)
        if synsets:
            return synsets[0].name()  # e.g., dog.n.01
        return word

    def _maybe_sense(self, word, pos=None):
        if self.use_wordnet and word and len(wn.synsets(word)) > 1:
            return self._get_word_sense(word, pos)
        return word

    def parse(self, text: str) -> list:
        text = text.strip().lower()
        text = re.sub(r'[.!?]+$', '', text)
        results = []

        # Helper to apply sense to a phrase? We'll apply only to simple words.
        # For multi-word phrases, we keep them as is (no sense tagging).

        # ========== TYPE/CLASS RELATIONSHIPS ==========
        m = re.match(r'(.+?) is a (.+)', text)
        if m:
            subj, obj = m.groups()
            subj = self._normalize(subj)
            obj = self._normalize(obj)
            # If the subject/object is a single word, tag it
            subj_sense = self._maybe_sense(subj, 'NOUN') if ' ' not in subj else subj
            obj_sense = self._maybe_sense(obj, 'NOUN') if ' ' not in obj else obj
            results.append(Relationship(subj_sense, "type", obj_sense, 1.0))
            return results

        m = re.match(r'a (.+?) is a (.+)', text)
        if m:
            subj, obj = m.groups()
            subj = self._normalize(subj)
            obj = self._normalize(obj)
            subj_sense = self._maybe_sense(subj, 'NOUN') if ' ' not in subj else subj
            obj_sense = self._maybe_sense(obj, 'NOUN') if ' ' not in obj else obj
            results.append(Relationship(subj_sense, "type", obj_sense, 1.0))
            return results

        m = re.match(r'(.+?) is an (.+)', text)
        if m:
            subj, obj = m.groups()
            subj = self._normalize(subj)
            obj = self._normalize(obj)
            subj_sense = self._maybe_sense(subj, 'NOUN') if ' ' not in subj else subj
            obj_sense = self._maybe_sense(obj, 'NOUN') if ' ' not in obj else obj
            results.append(Relationship(subj_sense, "type", obj_sense, 1.0))
            return results

        m = re.match(r'every (.+?) is a (.+)', text)
        if m:
            subj, obj = m.groups()
            subj = self._normalize(subj)
            obj = self._normalize(obj)
            subj_sense = self._maybe_sense(subj, 'NOUN') if ' ' not in subj else subj
            obj_sense = self._maybe_sense(obj, 'NOUN') if ' ' not in obj else obj
            results.append(Relationship(subj_sense, "type", obj_sense, 0.95))
            return results

        m = re.match(r'all (.+?) are (.+)', text)
        if m:
            subj, obj = m.groups()
            subj = self._normalize(subj)
            obj = self._normalize(obj)
            subj_sense = self._maybe_sense(subj, 'NOUN') if ' ' not in subj else subj
            obj_sense = self._maybe_sense(obj, 'NOUN') if ' ' not in obj else obj
            results.append(Relationship(subj_sense, "type", obj_sense, 0.9))
            return results

        m = re.match(r'(.+?) belongs to the group of (.+)', text)
        if m:
            subj, obj = m.groups()
            subj = self._normalize(subj)
            obj = self._normalize(obj)
            subj_sense = self._maybe_sense(subj, 'NOUN') if ' ' not in subj else subj
            obj_sense = self._maybe_sense(obj, 'NOUN') if ' ' not in obj else obj
            results.append(Relationship(subj_sense, "type", obj_sense, 0.9))
            return results

        m = re.match(r'(.+?) is a type of (.+)', text)
        if m:
            subj, obj = m.groups()
            subj = self._normalize(subj)
            obj = self._normalize(obj)
            subj_sense = self._maybe_sense(subj, 'NOUN') if ' ' not in subj else subj
            obj_sense = self._maybe_sense(obj, 'NOUN') if ' ' not in obj else obj
            results.append(Relationship(subj_sense, "type", obj_sense, 0.95))
            return results

        # ========== ABILITIES (CAN/CANNOT) ==========
        m = re.match(r'(.+?) can (.+)', text)
        if m:
            subj, action = m.groups()
            subj = self._normalize(subj)
            # Sense‑tag the action if it's a single verb
            action_sense = self._maybe_sense(action, 'VERB') if ' ' not in action else action
            predicate = f"can_{action_sense}"
            results.append(Relationship(subj, predicate, True, 1.0))
            return results

        m = re.match(r'(.+?) cannot (.+)', text)
        if m:
            subj, action = m.groups()
            subj = self._normalize(subj)
            action_sense = self._maybe_sense(action, 'VERB') if ' ' not in action else action
            predicate = f"can_{action_sense}"
            results.append(Relationship(subj, predicate, False, 1.0))
            return results

        m = re.match(r'(.+?) is able to (.+)', text)
        if m:
            subj, action = m.groups()
            subj = self._normalize(subj)
            action_sense = self._maybe_sense(action, 'VERB') if ' ' not in action else action
            predicate = f"can_{action_sense}"
            results.append(Relationship(subj, predicate, True, 0.95))
            return results

        m = re.match(r'(.+?) is unable to (.+)', text)
        if m:
            subj, action = m.groups()
            subj = self._normalize(subj)
            action_sense = self._maybe_sense(action, 'VERB') if ' ' not in action else action
            predicate = f"can_{action_sense}"
            results.append(Relationship(subj, predicate, False, 0.95))
            return results

        # ========== POSSESSION/ATTRIBUTES ==========
        m = re.match(r'(.+?) has (.+)', text)
        if m:
            subj, prop = m.groups()
            subj = self._normalize(subj)
            prop = self._normalize(prop)
            prop_sense = self._maybe_sense(prop, 'NOUN') if ' ' not in prop else prop
            results.append(Relationship(subj, "has", prop_sense, 1.0))
            return results

        m = re.match(r'(.+?) is characterized by (.+)', text)
        if m:
            subj, prop = m.groups()
            subj = self._normalize(subj)
            prop = self._normalize(prop)
            prop_sense = self._maybe_sense(prop, 'NOUN') if ' ' not in prop else prop
            results.append(Relationship(subj, "has", prop_sense, 0.9))
            return results

        m = re.match(r'(.+?) is equipped with (.+)', text)
        if m:
            subj, prop = m.groups()
            subj = self._normalize(subj)
            prop = self._normalize(prop)
            prop_sense = self._maybe_sense(prop, 'NOUN') if ' ' not in prop else prop
            results.append(Relationship(subj, "has", prop_sense, 0.9))
            return results

        # ========== LOCATIONS ==========
        m = re.match(r'(.+?) lives in (.+)', text)
        if m:
            subj, loc = m.groups()
            subj = self._normalize(subj)
            loc = self._normalize(loc)
            loc_sense = self._maybe_sense(loc, 'NOUN') if ' ' not in loc else loc
            results.append(Relationship(subj, "lives_in", loc_sense, 1.0))
            return results

        m = re.match(r'(.+?) can be found in (.+)', text)
        if m:
            subj, loc = m.groups()
            subj = self._normalize(subj)
            loc = self._normalize(loc)
            loc_sense = self._maybe_sense(loc, 'NOUN') if ' ' not in loc else loc
            results.append(Relationship(subj, "lives_in", loc_sense, 0.9))
            return results

        m = re.match(r'(.+?) inhabits (.+)', text)
        if m:
            subj, loc = m.groups()
            subj = self._normalize(subj)
            loc = self._normalize(loc)
            loc_sense = self._maybe_sense(loc, 'NOUN') if ' ' not in loc else loc
            results.append(Relationship(subj, "lives_in", loc_sense, 0.95))
            return results

        # ========== CAUSAL RELATIONS ==========
        m = re.match(r'(.+?) causes (.+)', text)
        if m:
            subj, effect = m.groups()
            subj = self._normalize(subj)
            effect = self._normalize(effect)
            effect_sense = self._maybe_sense(effect, 'NOUN') if ' ' not in effect else effect
            results.append(Relationship(subj, "causes", effect_sense, 1.0))
            return results

        m = re.match(r'(.+?) produces (.+)', text)
        if m:
            subj, product = m.groups()
            subj = self._normalize(subj)
            product = self._normalize(product)
            product_sense = self._maybe_sense(product, 'NOUN') if ' ' not in product else product
            results.append(Relationship(subj, "produces", product_sense, 1.0))
            return results

        m = re.match(r'(.+?) leads to (.+)', text)
        if m:
            subj, effect = m.groups()
            subj = self._normalize(subj)
            effect = self._normalize(effect)
            effect_sense = self._maybe_sense(effect, 'NOUN') if ' ' not in effect else effect
            results.append(Relationship(subj, "causes", effect_sense, 0.9))
            return results

        # ========== PART-OF RELATIONS ==========
        m = re.match(r'(.+?) is part of (.+)', text)
        if m:
            subj, whole = m.groups()
            subj = self._normalize(subj)
            whole = self._normalize(whole)
            subj_sense = self._maybe_sense(subj, 'NOUN') if ' ' not in subj else subj
            whole_sense = self._maybe_sense(whole, 'NOUN') if ' ' not in whole else whole
            results.append(Relationship(subj_sense, "is_part_of", whole_sense, 1.0))
            return results

        # ========== MADE-OF RELATIONS ==========
        m = re.match(r'(.+?) is made of (.+)', text)
        if m:
            subj, material = m.groups()
            subj = self._normalize(subj)
            material = self._normalize(material)
            subj_sense = self._maybe_sense(subj, 'NOUN') if ' ' not in subj else subj
            material_sense = self._maybe_sense(material, 'NOUN') if ' ' not in material else material
            results.append(Relationship(subj_sense, "is_made_of", material_sense, 1.0))
            return results

        # ========== COLORS ==========
        colors = ['red', 'blue', 'green', 'yellow', 'orange', 'purple', 'pink', 
                  'brown', 'black', 'white', 'gray', 'gold', 'silver']
        for color in colors:
            m = re.match(rf'(.+?) is {color}', text)
            if m:
                subj = m.group(1)
                subj = self._normalize(subj)
                subj_sense = self._maybe_sense(subj, 'NOUN') if ' ' not in subj else subj
                results.append(Relationship(subj_sense, "color", color, 1.0))
                return results

        m = re.match(r'(.+?) is typically (.+)', text)
        if m:
            subj, attr = m.groups()
            subj = self._normalize(subj)
            attr = self._normalize(attr)
            subj_sense = self._maybe_sense(subj, 'NOUN') if ' ' not in subj else subj
            attr_sense = self._maybe_sense(attr, 'ADJ') if ' ' not in attr else attr
            results.append(Relationship(subj_sense, "attribute", attr_sense, 0.8))
            return results

        # ========== SIZES ==========
        sizes = ['tiny', 'small', 'medium', 'large', 'huge', 'enormous', 'giant']
        for size in sizes:
            m = re.match(rf'(.+?) is {size}', text)
            if m:
                subj = m.group(1)
                subj = self._normalize(subj)
                subj_sense = self._maybe_sense(subj, 'NOUN') if ' ' not in subj else subj
                results.append(Relationship(subj_sense, "size", size, 1.0))
                return results

        # ========== NUMERIC FACTS (e.g., prosper rate) ==========
        m = re.match(r'(.+?) (?:has|have) (?:a )?([\w\s]+) (?:of|is) ([\d\.]+)', text)
        if m:
            subj, pred, val = m.groups()
            subj = self._normalize(subj)
            pred = self._normalize(pred)
            subj_sense = self._maybe_sense(subj, 'NOUN') if ' ' not in subj else subj
            pred_sense = self._maybe_sense(pred, 'NOUN') if ' ' not in pred else pred
            results.append(Relationship(subj_sense, pred_sense, val, 1.0))
            return results

        m = re.match(r'the ([\w\s]+) of (.+?) is ([\d\.]+)', text)
        if m:
            pred, subj, val = m.groups()
            subj = self._normalize(subj)
            pred = self._normalize(pred)
            subj_sense = self._maybe_sense(subj, 'NOUN') if ' ' not in subj else subj
            pred_sense = self._maybe_sense(pred, 'NOUN') if ' ' not in pred else pred
            results.append(Relationship(subj_sense, pred_sense, val, 1.0))
            return results

        # ========== COMPARISONS ==========
        m = re.match(r'(.+?) (?:is|are) (larger|faster|heavier|higher|lower|greater) than (.+)', text)
        if m:
            subj, comp, obj = m.groups()
            subj = self._normalize(subj)
            obj = self._normalize(obj)
            subj_sense = self._maybe_sense(subj, 'NOUN') if ' ' not in subj else subj
            obj_sense = self._maybe_sense(obj, 'NOUN') if ' ' not in obj else obj
            results.append(Relationship(subj_sense, f"{comp}_than", obj_sense, 0.95))
            return results

        # ========== SPACY FALLBACK ==========
        if self.nlp:
            doc = self.nlp(text)
            subject = None
            verb = None
            obj = None
            for token in doc:
                if token.dep_ in ("nsubj", "nsubjpass") and not subject:
                    subject = token.lemma_
                if token.dep_ == "ROOT" and token.pos_ == "VERB":
                    verb = token.lemma_
                if token.dep_ in ("dobj", "attr", "prep") and not obj:
                    obj = token.lemma_
            if subject and verb and obj:
                subject = self._normalize(subject)
                obj = self._normalize(obj)
                # Sense‑tag if single words
                verb_sense = self._maybe_sense(verb, 'VERB') if ' ' not in verb else verb
                obj_sense = self._maybe_sense(obj, 'NOUN') if ' ' not in obj else obj
                if verb in ("be", "is", "are"):
                    predicate = "type"
                elif verb == "can":
                    predicate = f"can_{obj_sense}"
                elif verb in ("has", "have"):
                    predicate = "has"
                elif verb in ("causes", "cause"):
                    predicate = "causes"
                elif verb in ("lives", "live"):
                    predicate = "lives_in"
                else:
                    predicate = verb_sense
                results.append(Relationship(subject, predicate, obj_sense, 1.0))
                return results

        return results