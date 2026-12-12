from dataclasses import dataclass, field
from typing import Any
from threading import RLock
import networkx as nx

@dataclass
class AppState:
    documents: dict[str, dict[str, Any]] = field(default_factory=dict)
    chunks: list[dict[str, Any]] = field(default_factory=list)
    graph: nx.Graph = field(default_factory=nx.MultiGraph)
    evaluation_metrics: dict[str, Any] = field(default_factory=dict)
    graph_lock: Any = field(default_factory=RLock)

state = AppState()
