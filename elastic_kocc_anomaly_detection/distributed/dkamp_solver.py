"""
DKAMP Anomaly Detection Solver.

A wrapper around DistributedKAMP that adapts it for solving quadratic
optimization problems arising in ElasticKOCC anomaly detection.

The DKAMP algorithm solves the overdetermined system y = A @ x iteratively,
which is equivalent to solving the quadratic program when A and y are
derived from the Cholesky decomposition of the QP matrices.
"""

import numpy as np
import networkx as nx
from numpy.typing import NDArray
from typing import List

from ..network.graph import MyGraph, Node
from ..network.topology_generators import create_dag


class DKAMPAnomalySolver:
    """
    Distributed Kalman-based Approximate Message Passing solver for anomaly detection.
    
    Solves optimization problems by transforming quadratic programs to the form
    y = A @ x and applying distributed consensus on a graph.
    """
    
    def __init__(self, alpha: float, tau: float, node_max_iter: int,
                 num_triggers: int, graph=None, A_list=None, y_list=None,
                 random_state=None, just_dag=False, verbose=False):
        if not 0 <= alpha <= 1:
            raise ValueError("alpha must be in [0, 1]")
        if node_max_iter <= 0:
            raise ValueError("node_max_iter must be positive")
        if num_triggers <= 0:
            raise ValueError("num_triggers must be positive")
        
        self.alpha = alpha
        self.tau = tau
        self.node_max_iter = node_max_iter
        self.num_triggers = num_triggers
        self.random_state = random_state
        self.verbose = verbose
        self.just_dag = just_dag
        self.rng = np.random.RandomState(random_state)
        
        # Handle graph creation
        if graph is None:
            self.graph = self._create_default_graph(5)
            self.num_nodes = 5
        else:
            self.graph = graph
            self.num_nodes = len(graph.nodes)
        
        # Handle A_list, y_list
        self.A_list = A_list if A_list is not None else []
        self.y_list = y_list if y_list is not None else []
        
        # Initialize node estimators
        self.node_estimators = []
    
    def _create_default_graph(self, num_nodes: int) -> nx.DiGraph:
        return create_dag(num_nodes, random_state=self.random_state)
    
    def fit(self):
        # Validate inputs
        if len(self.A_list) != len(self.y_list):
            raise ValueError("A_list and y_list must have the same length")
        
        # Adjust to number of nodes
        num_data_nodes = len(self.A_list)
        if num_data_nodes != self.num_nodes:
            self.num_nodes = max(self.num_nodes, num_data_nodes)
        
        # Create node estimators
        from ..core.kamp import KAMP
        self.node_estimators = [
            Node(estimator=KAMP(
                alpha=self.alpha, tau=self.tau, max_iter=self.node_max_iter,
                verbose=self.verbose
            ), name=str(i))
            for i in range(self.num_nodes)
        ]
        
        # Initialize graph
        self.my_graph = MyGraph(verbose=self.verbose)
        for i, node in enumerate(self.node_estimators):
            if i < len(self.A_list):
                node.fit(self.A_list[i], self.y_list[i])
                node.solve()
            self.my_graph.add_node(node, x=node.x if hasattr(node, "x") else np.zeros((1, 1)), 
                                   P=node.P if hasattr(node, "P") else np.eye(1))
        
        # Add edges
        for u, v in self.graph.edges():
            if u < len(self.node_estimators) and v < len(self.node_estimators):
                weight = np.clip(self.rng.normal(loc=0.5, scale=0.1), 0, 1)
                self.my_graph.add_edge(self.node_estimators[u], self.node_estimators[v], weight=weight)
        
        # Run distributed computation
        self._run_distributed()
        return self
    
    def _run_distributed(self):
        if self.just_dag:
            trigger_order = list(nx.topological_sort(self.graph))
            trigger_nodes = [self.node_estimators[i] for i in trigger_order if i < len(self.node_estimators)]
            trigger_sequence = trigger_nodes * (self.num_triggers // max(len(trigger_nodes), 1) + 1)
            self.rng.shuffle(trigger_sequence)
        else:
            trigger_sequence = self.rng.choice(
                self.node_estimators, size=self.num_triggers, replace=True
            )
        
        for selected_node in trigger_sequence:
            self.my_graph.trigger(selected_node, inplace=True)
        
        # Final aggregation
        for node in self.node_estimators:
            self.my_graph.total_in_degree(node, inplace=True)
    
    def solve(self) -> NDArray:
        valid_estimates = [node.x for node in self.node_estimators if hasattr(node, "x") and node.x is not None]
        if not valid_estimates:
            raise ValueError("No valid estimates found.")
        return np.mean(valid_estimates, axis=0)
    
    def get_node_estimates(self) -> List[NDArray]:
        return [node.x for node in self.node_estimators if hasattr(node, "x")]
