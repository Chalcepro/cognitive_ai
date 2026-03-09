import json
from typing import Dict, List, Any, Optional, Set
from datetime import datetime

class Node:
    """Represents a concept or entity in the knowledge graph."""
    def __init__(self, name: str, node_type: str = "entity"):
        self.name = name
        self.node_type = node_type  # "class" or "entity"
        self.properties: Dict[str, Any] = {}  # For fast lookup (optional)

    def __repr__(self):
        return f"Node({self.name}, {self.node_type})"

class Relationship:
    """Represents a weighted fact between two nodes."""
    def __init__(self, subject: str, predicate: str, object: Any, weight: float,
                 source: str = "user", timestamp: Optional[str] = None):
        self.subject = subject
        self.predicate = predicate
        self.object = object
        self.weight = weight
        self.source = source
        self.timestamp = timestamp or datetime.now().isoformat()
        self.derived = False          # Will be set if inferred
        self.parent_facts: List[str] = []  # IDs of facts that derived this

    def to_dict(self):
        return {
            "subject": self.subject,
            "predicate": self.predicate,
            "object": self.object,
            "weight": self.weight,
            "source": self.source,
            "timestamp": self.timestamp,
            "derived": self.derived,
            "parent_facts": self.parent_facts
        }

    @classmethod
    def from_dict(cls, data):
        rel = cls(data["subject"], data["predicate"], data["object"],
                  data["weight"], data["source"], data["timestamp"])
        rel.derived = data.get("derived", False)
        rel.parent_facts = data.get("parent_facts", [])
        return rel

    def __repr__(self):
        return f"({self.subject} --{self.predicate}--> {self.object} [{self.weight}])"

class KnowledgeGraph:
    def __init__(self):
        self.nodes: Dict[str, Node] = {}          # name -> Node
        self.relationships: List[Relationship] = []
        self.exceptions: Dict[str, Dict[str, Any]] = {}  # subject -> {predicate: object}
        # For quick access: index by (subject, predicate)
        self._index: Dict[tuple, List[Relationship]] = {}

    def add_node(self, name: str, node_type: str = "entity") -> Node:
        if name not in self.nodes:
            self.nodes[name] = Node(name, node_type)
        return self.nodes[name]

    def add_relationship(self, rel: Relationship):
        # Add nodes if they don't exist (subject and object if string)
        self.add_node(rel.subject, "entity")  # will be corrected if class exists
        if isinstance(rel.object, str):
            self.add_node(rel.object, "entity")
        self.relationships.append(rel)
        key = (rel.subject, rel.predicate)
        if key not in self._index:
            self._index[key] = []
        self._index[key].append(rel)

    def get_relationships(self, subject: str, predicate: Optional[str] = None) -> List[Relationship]:
        """Return all relationships for a given subject and optional predicate."""
        if predicate:
            return self._index.get((subject, predicate), [])
        else:
            return [r for r in self.relationships if r.subject == subject]

    def remove_relationship(self, rel: Relationship):
        self.relationships.remove(rel)
        key = (rel.subject, rel.predicate)
        if key in self._index and rel in self._index[key]:
            self._index[key].remove(rel)

    def set_exception(self, subject: str, predicate: str, object: Any):
        """Store an exception for a specific subject-predicate pair."""
        if subject not in self.exceptions:
            self.exceptions[subject] = {}
        self.exceptions[subject][predicate] = object

    def get_exception(self, subject: str, predicate: str) -> Optional[Any]:
        """Return exception object if exists, else None."""
        return self.exceptions.get(subject, {}).get(predicate)

    def clear_exception(self, subject: str, predicate: str):
        if subject in self.exceptions and predicate in self.exceptions[subject]:
            del self.exceptions[subject][predicate]
            if not self.exceptions[subject]:
                del self.exceptions[subject]

    def to_dict(self):
        return {
            "nodes": {name: {"type": node.node_type, "properties": node.properties}
                      for name, node in self.nodes.items()},
            "relationships": [r.to_dict() for r in self.relationships],
            "exceptions": self.exceptions
        }

    @classmethod
    def from_dict(cls, data):
        kg = cls()
        for name, ndata in data.get("nodes", {}).items():
            node = Node(name, ndata.get("type", "entity"))
            node.properties = ndata.get("properties", {})
            kg.nodes[name] = node
        kg.relationships = [Relationship.from_dict(r) for r in data.get("relationships", [])]
        # rebuild index
        for r in kg.relationships:
            key = (r.subject, r.predicate)
            kg._index.setdefault(key, []).append(r)
        kg.exceptions = data.get("exceptions", {})
        return kg