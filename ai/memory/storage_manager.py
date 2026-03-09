import json
import os
from knowledge.knowledge_graph import KnowledgeGraph

class StorageManager:
    def __init__(self, data_dir="data"):
        self.data_dir = data_dir
        os.makedirs(data_dir, exist_ok=True)

    def save(self, kg: KnowledgeGraph, filename="knowledge.json"):
        path = os.path.join(self.data_dir, filename)
        with open(path, "w") as f:
            json.dump(kg.to_dict(), f, indent=2)

    def load(self, filename="knowledge.json") -> KnowledgeGraph:
        path = os.path.join(self.data_dir, filename)
        if not os.path.exists(path):
            return KnowledgeGraph()
        with open(path, "r") as f:
            data = json.load(f)
        return KnowledgeGraph.from_dict(data)