import json
import os
from knowledge.knowledge_graph import KnowledgeGraph
from core.experience_memory import ExperienceMemory
from memory.sqlite_storage import SQLiteStorage

class StorageManager:
    def __init__(self, data_dir="data"):
        self.data_dir = data_dir
        os.makedirs(data_dir, exist_ok=True)
        db_path = os.path.join(data_dir, "cognitive_knowledge.db")
        self.sqlite = SQLiteStorage(db_path=db_path)
        
        # Auto-migrate legacy JSON if DB is empty
        legacy_json = os.path.join(data_dir, "knowledge.json")
        if self.sqlite.count_facts() == 0 and os.path.exists(legacy_json):
            self.sqlite.migrate_legacy_json(legacy_json)

    def save(self, kg: KnowledgeGraph, memory: ExperienceMemory = None, filename=None):
        """Save KnowledgeGraph and Memory into SQLite."""
        self.sqlite.save_from_kg_and_memory(kg, memory)

    def load(self, filename=None) -> tuple:
        """Load KnowledgeGraph and Memory from SQLite."""
        kg = KnowledgeGraph()
        memory = ExperienceMemory()
        self.sqlite.load_into_kg(kg)
        self.sqlite.load_into_memory(memory)
        return kg, memory