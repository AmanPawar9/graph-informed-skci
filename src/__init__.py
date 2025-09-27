"""
Graph-Informed Signature Kernels for Causal Discovery (GI-SKCI)

This package implements a novel causal discovery algorithm that extends 
the Signature Kernel Conditional Independence (SKCI) test by incorporating 
prior structural knowledge from a biomedical knowledge graph.
"""

from .data_loader import generate_synthetic_data, segment_time_series
from .gnn_embedder import generate_gnn_embeddings, GCN
from .gi_kernel import get_graph_similarity_score, compute_gi_kcit_statistic
from .skci_test import gi_skci_test, prepare_path
from .pc_algorithm import pc_algorithm

__version__ = "0.1.0"
__author__ = "Graph-Informed SKCI Team"

__all__ = [
    "generate_synthetic_data",
    "segment_time_series", 
    "generate_gnn_embeddings",
    "GCN",
    "get_graph_similarity_score",
    "compute_gi_kcit_statistic",
    "gi_skci_test",
    "prepare_path",
    "pc_algorithm"
]
