"""
clean_knowledge.py
Removes leading articles from entity names and optionally adds sense tags? 
We'll just do article cleanup for now.
"""
import json
import re
import os

def normalize(name):
    if not isinstance(name, str):
        return name
    name = name.strip()
    return re.sub(r'^(a |an |the )', '', name, flags=re.I).strip()

def main():
    path = 'data/knowledge.json'
    backup = 'data/knowledge.json.bak'
    if not os.path.exists(path):
        print("knowledge.json not found.")
        return
    os.rename(path, backup)
    with open(backup, 'r') as f:
        data = json.load(f)

    # Clean node names
    new_nodes = {}
    for old, nd in data.get('nodes', {}).items():
        new = normalize(old)
        new_nodes[new] = nd

    # Clean relationships
    new_rels = []
    for rel in data.get('relationships', []):
        rel['subject'] = normalize(rel['subject'])
        if isinstance(rel['object'], str):
            rel['object'] = normalize(rel['object'])
        new_rels.append(rel)

    # Clean exceptions
    new_exc = {}
    for subj, preds in data.get('exceptions', {}).items():
        new_exc[normalize(subj)] = preds

    data['nodes'] = new_nodes
    data['relationships'] = new_rels
    data['exceptions'] = new_exc

    with open(path, 'w') as f:
        json.dump(data, f, indent=2)
    print("Knowledge base cleaned. Original backed up as .bak")

if __name__ == '__main__':
    main()