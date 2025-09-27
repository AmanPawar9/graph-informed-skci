import torch
import torch.nn as nn
import networkx as nx
from torch_geometric.nn import GCNConv
from torch_geometric.data import Data
from torch_geometric.utils import from_networkx
from typing import List, Dict, Tuple

class GCN(nn.Module):
    """A simple Graph Convolutional Network."""
    def __init__(self, in_channels: int, hidden_channels: int, out_channels: int):
        super().__init__()
        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, out_channels)

    def forward(self, data: Data) -> torch.Tensor:
        x, edge_index = data.x, data.edge_index
        x = self.conv1(x, edge_index).relu()
        x = self.conv2(x, edge_index)
        return x

def generate_gnn_embeddings(
    knowledge_graph_edges: List[Tuple[str, str]],
    variables: List[str],
    embedding_dim: int = 16,
    seed: int = 42) -> Dict[str, torch.Tensor]:
    """
    Generates node embeddings from a knowledge graph using a GCN.

    Args:
        knowledge_graph_edges (List[Tuple[str, str]]): List of edges defining the graph.
        variables (List[str]): The complete list of variable names (nodes).
        embedding_dim (int): The dimensionality of the output embeddings.
        seed (int): Random seed for reproducibility.

    Returns:
        Dict[str, torch.Tensor]: A dictionary mapping variable names to their embedding vectors.
    """
    torch.manual_seed(seed)
    
    # 1. Create NetworkX graph
    g = nx.Graph()
    g.add_nodes_from(variables)
    g.add_edges_from(knowledge_graph_edges)

    # 2. Convert to PyTorch Geometric data object
    node_map = {name: i for i, name in enumerate(variables)}
    
    # Convert NetworkX to PyTorch Geometric format
    edge_list = [(node_map[u], node_map[v]) for u, v in g.edges()]
    if edge_list:
        edge_index = torch.tensor(edge_list, dtype=torch.long).t().contiguous()
    else:
        # Handle case with no edges
        edge_index = torch.empty((2, 0), dtype=torch.long)
    
    # Create data object
    data = Data(x=torch.eye(len(variables)), edge_index=edge_index)

    # 3. Initialize and run GCN model
    model = GCN(in_channels=len(variables), hidden_channels=32, out_channels=embedding_dim)
    model.eval()  # No training needed, just a forward pass for static embeddings
    
    with torch.no_grad():
        embeddings_tensor = model(data)

    # 4. Map embeddings back to variable names
    embeddings_dict = {
        name: embeddings_tensor[node_map[name]] for name in variables
    }
    
    return embeddings_dict