import logging
import re
import networkx as nx
from .state import state
from .config import NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD

logger = logging.getLogger(__name__)

ENTITY_PATTERNS = [
    ("EMAIL", r"\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b"),
    ("DATE", r"\b(?:\d{1,2}[-/]\d{1,2}[-/]\d{2,4}|(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{1,2},?\s+\d{4})\b"),
    ("MONEY", r"(?:₹|\$|€|£)\s?\d[\d,]*(?:\.\d{1,2})?"),
    ("POLICY", r"\bpolicy(?:\s+(?:number|no\.?|id))?[\s#:-]+(?=[A-Z0-9-]*\d)(?P<value>[A-Z0-9][A-Z0-9-]{2,})\b"),
    ("CLAIM", r"\bclaim(?:\s+(?:number|no\.?|id))?[\s#:-]+(?=[A-Z0-9-]*\d)(?P<value>[A-Z0-9][A-Z0-9-]{2,})\b"),
    ("PREMIUM", r"\bpremium(?:\s+(?:is|of))?\s*[:=]?\s*(?P<value>(?:₹|\$|€|£)?\s?\d[\d,]*(?:\.\d{1,2})?)"),
    ("DEDUCTIBLE", r"\bdeductible(?:\s+(?:is|of))?\s*[:=]?\s*(?P<value>(?:₹|\$|€|£)?\s?\d[\d,]*(?:\.\d{1,2})?)"),
    ("INSURED_PARTY", r"\b(?:insured(?:\s+party)?|policyholder)\s*[:=]?\s+(?P<value>[^.;,\n]+)"),
    ("INSURER", r"\binsurer\s*[:=]?\s+(?P<value>[^.;,\n]+)"),
    ("COVERAGE", r"\b(?:covers?|coverage(?:\s+includes?)?)\s+(?P<value>[^.;\n]+?)(?=\s+(?:and\s+)?(?:excludes?|exclusion|does\s+not\s+cover)\b|[.;\n]|$)"),
    ("EXCLUSION", r"\b(?:excludes?|exclusion(?:s)?(?:\s+(?:include|are|is))?)\s+(?P<value>[^.;\n]+)"),
    ("INCIDENT", r"\b(?:incident|accident)(?:\s+description)?\s*[:=]\s*(?P<value>[^.;\n]+?)(?=\s+(?:occurred|on)\b|[.;\n]|$)"),
    ("ID", r"\b(?:invoice|order|ticket)[\s#:-]*(?=[A-Z0-9-]*\d)[A-Z0-9-]{3,}\b"),
    ("ORG", r"\b[A-Z][A-Za-z&.-]+(?:\s+[A-Z][A-Za-z&.-]+){0,3}\s+(?:Ltd|Limited|Inc|Corp|Technologies|University)\b")
]


RELATION_CUES = {
    "LINKED_TO": r"\blinked to\b",
    "ISSUED_BY": r"\bissued by\b",
    "INSURES": r"\binsures?\b",
    "COVERS": r"\bcover(?:s|ed)?\b",
    "EXCLUDES": r"\b(?:exclud(?:e|es|ed)|exclusion|not covered|does not cover)\b",
    "HAS_PREMIUM": r"\bpremium\b",
    "HAS_DEDUCTIBLE": r"\bdeductible\b",
    "FILED_BY": r"\bfiled by\b",
    "OCCURRED_ON": r"\boccurred on\b",
}

RELATION_ENDPOINT_TYPES = {
    "LINKED_TO": ({"CLAIM"}, {"POLICY"}),
    "ISSUED_BY": ({"POLICY"}, {"INSURER", "ORG", "ORGANIZATION"}),
    "INSURES": ({"INSURER", "ORG", "ORGANIZATION"}, {"INSURED_PARTY", "ORG", "ORGANIZATION"}),
    "COVERS": ({"POLICY"}, {"COVERAGE"}),
    "EXCLUDES": ({"POLICY"}, {"EXCLUSION"}),
    "HAS_PREMIUM": ({"POLICY"}, {"PREMIUM"}),
    "HAS_DEDUCTIBLE": ({"POLICY"}, {"DEDUCTIBLE"}),
    "FILED_BY": ({"CLAIM"}, {"INSURED_PARTY", "PERSON", "ORG", "ORGANIZATION"}),
    "OCCURRED_ON": ({"INCIDENT"}, {"DATE"}),
}


def extract_entities(text: str) -> list[dict]:
    found = []
    for label, pattern in ENTITY_PATTERNS:
        flags = 0 if label == "ORG" else re.I
        for match in re.finditer(pattern, text, flags=flags):
            value = match.groupdict().get("value") or match.group(0)
            name = " ".join(value.strip().split())
            if label == "EMAIL":
                name = name.casefold()
            elif label in {"ID", "CLAIM", "POLICY"}:
                name = name.upper()
            if name:
                found.append({
                    "name": name,
                    "type": label,
                    "evidence_text": match.group(0).strip(),
                    "start_char": match.start(),
                    "end_char": match.end(),
                })
    # Preserve order and uniqueness.
    seen, unique = set(), []
    for item in found:
        key = (re.sub(r"\W+", "", item["name"].casefold()), item["type"])
        if key not in seen:
            seen.add(key); unique.append(item)
    return unique


def extract_explicit_relationships(text: str, entities: list[dict]) -> list[dict]:
    relationships = []
    seen = set()
    for relation, cue in RELATION_CUES.items():
        source_types, target_types = RELATION_ENDPOINT_TYPES[relation]
        for source in entities:
            if source["type"] not in source_types:
                continue
            for target in entities:
                if target["type"] not in target_types:
                    continue
                if source is target or source["name"].casefold() == target["name"].casefold():
                    continue
                pattern = (
                    rf"(?P<evidence>{re.escape(source['name'])}[^.;\n]{{0,100}}?"
                    rf"{cue}[^.;\n]{{0,100}}?{re.escape(target['name'])})"
                )
                match = re.search(pattern, text, flags=re.IGNORECASE | re.DOTALL)
                if match is None:
                    continue
                evidence = match.group("evidence").strip()
                if relation == "COVERS" and re.search(
                    r"\b(?:does not|doesn't|never|not)\s+(?:\w+\s+){0,2}cover\b",
                    evidence,
                    flags=re.IGNORECASE,
                ):
                    continue
                key = (source["name"].casefold(), relation, target["name"].casefold())
                if key in seen:
                    continue
                seen.add(key)
                relationships.append({
                    "source": source["name"],
                    "relation": relation,
                    "target": target["name"],
                    "evidence_text": evidence,
                    "start_char": match.start("evidence"),
                    "end_char": match.end("evidence"),
                })
    return relationships


def add_document_graph(document_id: str, filename: str, text: str, graph=None):
    g = state.graph if graph is None else graph
    doc_node = f"document:{document_id}"
    g.add_node(doc_node, label=filename, type="DOCUMENT")
    entities = extract_entities(text)
    entity_nodes = {}
    for ent in entities:
        node = f'{ent["type"]}:{ent["name"]}'
        entity_nodes.setdefault(ent["name"].casefold(), node)
        g.add_node(node, label=ent["name"], type=ent["type"])
        _add_edge(
            g, doc_node, node, f"MENTIONS:{document_id}",
            relation="MENTIONS", document_id=document_id, provenance="extracted",
            evidence_text=ent["evidence_text"], start_char=ent["start_char"], end_char=ent["end_char"],
        )
    for relationship in extract_explicit_relationships(text, entities):
        source_node = entity_nodes.get(relationship["source"].casefold())
        target_node = entity_nodes.get(relationship["target"].casefold())
        if source_node is None or target_node is None:
            continue
        _add_edge(
            g, source_node, target_node,
            f'{relationship["relation"]}:{document_id}',
            relation=relationship["relation"], document_id=document_id, provenance="extracted",
            asserted_source=source_node, asserted_target=target_node,
            evidence_text=relationship["evidence_text"],
            start_char=relationship["start_char"], end_char=relationship["end_char"],
        )
    # Simple co-occurrence edges are explicitly marked as inferred.
    for i, left in enumerate(entities):
        for right in entities[i+1:i+4]:
            a, b = f'{left["type"]}:{left["name"]}', f'{right["type"]}:{right["name"]}'
            if a != b:
                _add_edge(g, a, b, f"CO_OCCURS:{document_id}", relation="CO_OCCURS", inferred=True, provenance="inferred", document_id=document_id)
    if graph is None:
        persist_neo4j(doc_node, filename, entities)
    return entities


def _add_edge(graph, source, target, key, **properties):
    if graph.is_multigraph():
        if graph.has_edge(source, target):
            for existing in graph[source][target].values():
                if (
                    existing.get("relation") == properties.get("relation")
                    and existing.get("document_id") == properties.get("document_id")
                ):
                    existing.update(properties)
                    return
        graph.add_edge(source, target, key=key, **properties)
    elif not graph.has_edge(source, target):
        graph.add_edge(source, target, **properties)

def persist_neo4j(doc_node, filename, entities):
    if not NEO4J_URI: return
    try:
        from neo4j import GraphDatabase
        driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
        with driver.session() as session:
            session.run("MERGE (d:Document {id:$id}) SET d.name=$name", id=doc_node, name=filename)
            for e in entities:
                session.run("MERGE (n:Entity {name:$name, type:$type})", name=e["name"], type=e["type"])
                session.run("MATCH (d:Document {id:$id}), (n:Entity {name:$name, type:$type}) MERGE (d)-[:MENTIONS]->(n)",
                            id=doc_node, name=e["name"], type=e["type"])
        driver.close()
    except Exception as exc:
        logger.warning(
            "Neo4j graph mirror unavailable (%s); relational graph remains authoritative.",
            type(exc).__name__,
        )
        return

def traverse(entity: str, depth: int = 2, algorithm: str = "bfs", graph=None):
    graph = state.graph if graph is None else graph
    matches = [n for n,d in graph.nodes(data=True) if entity.lower() in str(d.get("label", n)).lower()]
    if not matches: return {"nodes": [], "edges": [], "message": "No matching entity found."}
    start = matches[0]
    if algorithm.lower() == "dfs":
        visited = list(nx.dfs_preorder_nodes(graph, start, depth_limit=depth))
    else:
        visited = list(nx.bfs_tree(graph, start, depth_limit=depth).nodes())
    sub = graph.subgraph(visited)
    return {"nodes":[{"id":n, **graph.nodes[n]} for n in sub.nodes],
            "edges":[{"source":a,"target":b,**d} for a,b,d in sub.edges(data=True)]}


def shortest_path(source: str, target: str, graph=None):
    graph = state.graph if graph is None else graph
    source_matches = [node for node, data in graph.nodes(data=True) if source.casefold() == str(data.get("label", node)).casefold()]
    target_matches = [node for node, data in graph.nodes(data=True) if target.casefold() == str(data.get("label", node)).casefold()]
    if not source_matches or not target_matches:
        return {"path": [], "message": "Source or target entity was not found."}
    try:
        path = nx.shortest_path(graph, source_matches[0], target_matches[0])
    except nx.NetworkXNoPath:
        return {"path": [], "message": "No path connects the selected entities."}
    return {
        "path": [{"id": node, **graph.nodes[node]} for node in path],
        "length": len(path) - 1,
    }


def delete_document_graph(document_id: str) -> None:
    with state.graph_lock:
        graph = state.graph
        document_node = f"document:{document_id}"
        if graph.is_multigraph():
            stale = [
                (source, target, key)
                for source, target, key, data in graph.edges(keys=True, data=True)
                if data.get("document_id") == document_id
            ]
            referenced = {
                endpoint
                for source, target, _key in stale
                for endpoint in (source, target)
            }
            graph.remove_edges_from(stale)
        else:
            referenced = set(graph.neighbors(document_node)) if document_node in graph else set()
        if document_node in graph:
            referenced.update(graph.neighbors(document_node))
            graph.remove_node(document_node)
        referenced.discard(document_node)
        for node in referenced:
            if node in graph and graph.degree(node) == 0:
                graph.remove_node(node)
