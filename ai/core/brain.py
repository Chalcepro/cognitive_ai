from knowledge.knowledge_graph import KnowledgeGraph
from learning.learning_interface import LearningInterface
from memory.storage_manager import StorageManager
from core.decision_engine import DecisionEngine
from core.reasoning_engine import ReasoningEngine
from core.qa import QuestionAnswerer          # <-- new import

class Brain:
    def __init__(self):
        self.storage = StorageManager()
        self.kg = self.storage.load()
        self.learning = LearningInterface(self.kg)
        self.reasoner = ReasoningEngine(self.kg)
        self.decision = DecisionEngine(self.kg)
        self.qa = QuestionAnswerer(self.kg)    # <-- new attribute

    def learn(self, text: str, source: str = "user", run_inference: bool = True):
        added = self.learning.process_input(text, source, run_inference=run_inference)
        return added

    def ask(self, subject: str, predicate: str):
        result = self.reasoner.get_property(subject, predicate)
        if result:
            obj, weight, _ = result
            return obj, weight
        return None

    def answer_question(self, question: str) -> str:
        return self.qa.answer(question)

    def decide(self, situation: str):
        return self.decision.decide(situation)

    def save(self):
        self.storage.save(self.kg)

    def load(self):
        self.kg = self.storage.load()
        # Update references
        self.learning.kg = self.kg
        self.learning.contradiction_detector.kg = self.kg
        self.learning.reasoner.kg = self.kg
        self.reasoner.kg = self.kg
        self.decision.kg = self.kg
        self.decision.reasoner.kg = self.kg
        self.qa.kg = self.kg                    # <-- update qa too
        self.qa.reasoner.kg = self.kg