import networkx as nx
from sqlalchemy.dialects.postgresql import insert as postgresql_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from .db_models import GraphEdge, GraphNode
from .state import state


def persist_graph(db: Session) -> None:
    with state.graph_lock:
        dialect = db.get_bind().dialect.name
        insert = postgresql_insert if dialect == "postgresql" else sqlite_insert
        for node_id, properties in state.graph.nodes(data=True):
            values = {
                "id": node_id,
                "label": str(properties.get("label", node_id))[:512],
                "node_type": str(properties.get("type", "ENTITY"))[:32],
                "properties": {key: value for key, value in properties.items() if key not in {"label", "type"}},
            }
            statement = insert(GraphNode).values(**values).on_conflict_do_update(
                index_elements=[GraphNode.id],
                set_={key: value for key, value in values.items() if key != "id"},
            )
            db.execute(statement)
        db.flush()
        for source, target, properties in state.graph.edges(data=True):
            if source > target:
                source, target = target, source
            relation = str(properties.get("relation", "RELATED"))[:100]
            document_id = properties.get("document_id")
            values = {
                "source_id": source,
                "target_id": target,
                "relation": relation,
                "document_id": document_id,
                "properties": {key: value for key, value in properties.items() if key not in {"relation", "document_id"}},
            }
            db.execute(insert(GraphEdge).values(**values).on_conflict_do_nothing(
                index_elements=[GraphEdge.source_id, GraphEdge.target_id, GraphEdge.relation, GraphEdge.document_id]
            ))


def restore_graph(db: Session) -> None:
    graph = nx.MultiGraph()
    for node in db.scalars(select(GraphNode)).all():
        graph.add_node(node.id, label=node.label, type=node.node_type, **(node.properties or {}))
    for edge in db.scalars(select(GraphEdge)).all():
        graph.add_edge(edge.source_id, edge.target_id, relation=edge.relation, document_id=edge.document_id, **(edge.properties or {}))
    with state.graph_lock:
        state.graph = graph


def remove_document_graph(db: Session, document_id: str) -> None:
    document_node = f"document:{document_id}"
    node = db.get(GraphNode, document_node)
    if node is None:
        return
    referenced = set(db.scalars(
        select(GraphEdge.source_id).where(GraphEdge.document_id == document_id)
        .union(select(GraphEdge.target_id).where(GraphEdge.document_id == document_id))
    ).all())
    referenced.discard(document_node)
    db.execute(delete(GraphEdge).where(
        (GraphEdge.document_id == document_id)
        | (GraphEdge.source_id == document_node)
        | (GraphEdge.target_id == document_node)
    ))
    db.delete(node)
    for entity_id in referenced:
        if db.scalar(select(GraphEdge.id).where((GraphEdge.source_id == entity_id) | (GraphEdge.target_id == entity_id)).limit(1)) is None:
            entity = db.get(GraphNode, entity_id)
            if entity is not None:
                db.delete(entity)
    with state.graph_lock:
        if state.graph.is_multigraph():
            stale = [
                (source, target, key)
                for source, target, key, data in state.graph.edges(keys=True, data=True)
                if data.get("document_id") == document_id
            ]
            state.graph.remove_edges_from(stale)
        if document_node in state.graph:
            state.graph.remove_node(document_node)
        for entity_id in referenced:
            if entity_id in state.graph and state.graph.degree(entity_id) == 0:
                state.graph.remove_node(entity_id)
