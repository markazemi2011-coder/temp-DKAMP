"""
Network module for graph-based distributed computation.

Provides graph data structures and topology generators for
Distributed Kalman Approximate Message Passing.
"""

from .graph import MyGraph, Node
from .topology_generators import (
    create_dag, create_directed_with_cycles, create_directed_with_cycles_and_loops,
    create_star_with_extra_edges, create_leafs_to_final_node,
    create_tree_with_leaf_connections, create_bidirectional
)
from .random_digraphs import create_strongly_connected_graph

__all__ = [
    "MyGraph", "Node",
    "create_dag", "create_directed_with_cycles", "create_directed_with_cycles_and_loops",
    "create_star_with_extra_edges", "create_leafs_to_final_node",
    "create_tree_with_leaf_connections", "create_bidirectional",
    "create_strongly_connected_graph"
]
