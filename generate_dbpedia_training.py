"""
Generate training data from DBpedia (Wikipedia structured data)
Reliable version with retry logic and correct SPARQL prefixes
"""

import requests
import time
import random

DBPEDIA_SPARQL = "https://dbpedia.org/sparql"

HEADERS = {
    "User-Agent": "CognitiveAI-Trainer/1.0",
    "Accept": "application/sparql-results+json"
}

# SPARQL prefixes required by DBpedia
PREFIXES = """
PREFIX dbo: <http://dbpedia.org/ontology/>
PREFIX dbr: <http://dbpedia.org/resource/>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
"""

CATEGORIES = [
    ("Animal", "animal"),
    ("Plant", "plant"),
    ("Food", "food"),
    ("Vehicle", "vehicle"),
    ("Profession", "profession"),
    ("Country", "country"),
    ("CelestialBody", "celestial body"),
    ("Company", "company"),
    ("Software", "software")
]


def query_dbpedia(query, retries=3):
    """Execute SPARQL query safely"""
    full_query = PREFIXES + query

    for attempt in range(retries):
        try:
            response = requests.post(
                DBPEDIA_SPARQL,
                data={"query": full_query, "format": "json"},
                headers=HEADERS,
                timeout=30
            )

            response.raise_for_status()
            data = response.json()

            return data["results"]["bindings"]

        except Exception as e:
            print(f"Query attempt {attempt+1} failed: {e}")
            time.sleep(2)

    return []


def fetch_entities_by_type(dbpedia_class, limit=200):
    """Fetch entities from DBpedia"""
    query = f"""
    SELECT DISTINCT ?entity ?label WHERE {{
        ?entity a dbo:{dbpedia_class} .
        ?entity rdfs:label ?label .
        FILTER(lang(?label)='en')
    }}
    LIMIT {limit}
    """

    return query_dbpedia(query)


def fetch_facts(entity_uri):
    """Fetch properties for entity"""
    query = f"""
    SELECT ?property ?value WHERE {{
        <{entity_uri}> ?property ?value .
        FILTER (lang(?value)='en' || lang(?value)='')
    }}
    LIMIT 15
    """

    return query_dbpedia(query)


def uri_to_name(uri):
    """Convert DBpedia URI to readable text"""
    return uri.split("/")[-1].replace("_", " ").lower()


def property_to_predicate(prop_uri):
    """Simplify property names"""
    prop = prop_uri.split("/")[-1].lower()

    mapping = {
        "birthplace": "born_in",
        "country": "located_in",
        "location": "located_in",
        "profession": "profession",
        "occupation": "profession",
        "genus": "type",
        "kingdom": "type"
    }

    return mapping.get(prop, prop)


def generate_training_data(output_file, max_per_category=200):

    sentences = []
    used = set()

    for db_class, name in CATEGORIES:

        print(f"\nFetching {name}...")

        entities = fetch_entities_by_type(db_class, max_per_category)

        print(f"Found {len(entities)} entities")

        for ent in entities:

            uri = ent["entity"]["value"]
            label = ent["label"]["value"]

            # Type fact
            sent = f"{label} is a {name}"

            if sent not in used:
                sentences.append(sent)
                used.add(sent)

            facts = fetch_facts(uri)

            for f in facts:

                prop_uri = f["property"]["value"]
                value = f["value"]["value"]

                if len(value) > 80:
                    continue

                predicate = property_to_predicate(prop_uri)

                sentence = f"{label} {predicate} {value}"

                if sentence not in used:
                    sentences.append(sentence)
                    used.add(sentence)

            time.sleep(0.15)

    random.shuffle(sentences)

    with open(output_file, "w", encoding="utf-8") as f:
        for s in sentences:
            f.write(s + "\n")

    print("\nTraining data created!")
    print("Sentences:", len(sentences))
    print("Saved to:", output_file)


if __name__ == "__main__":
    generate_training_data("dbpedia_training.txt", max_per_category=200)