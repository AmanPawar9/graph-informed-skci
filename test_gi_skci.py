"""
Test script to verify the GI-SKCI implementation works correctly.
"""
import sys
import os
import numpy as np
import networkx as nx
import torch

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

def test_data_loader():
    """Test the data loading functionality."""
    print("Testing data_loader...")
    from data_loader import generate_synthetic_data, segment_time_series
    
    variables = ['A', 'B', 'C']
    graph = nx.DiGraph([('A', 'B')])
    graph.add_nodes_from(variables)
    
    data = generate_synthetic_data(graph, num_samples=100, variables=variables)
    assert data.shape == (100, 3), f"Expected shape (100, 3), got {data.shape}"
    
    segmented = segment_time_series(data, window_size=10, step=1)
    expected_windows = (100 - 10) // 1 + 1
    assert segmented['A'].shape == (expected_windows, 10, 1), f"Wrong segmentation shape: {segmented['A'].shape}"
    
    print("✓ data_loader tests passed")

def test_gnn_embedder():
    """Test the GNN embedding functionality."""
    print("Testing gnn_embedder...")
    from gnn_embedder import generate_gnn_embeddings
    
    variables = ['A', 'B', 'C']
    edges = [('A', 'B'), ('B', 'C')]
    
    embeddings = generate_gnn_embeddings(edges, variables, embedding_dim=4)
    
    assert len(embeddings) == 3, f"Expected 3 embeddings, got {len(embeddings)}"
    assert embeddings['A'].shape == torch.Size([4]), f"Wrong embedding shape: {embeddings['A'].shape}"
    
    print("✓ gnn_embedder tests passed")

def test_gi_kernel():
    """Test the graph-informed kernel functionality."""
    print("Testing gi_kernel...")
    from gi_kernel import get_graph_similarity_score, compute_gi_kcit_statistic
    
    # Test similarity score
    emb1 = torch.randn(4)
    emb2 = torch.randn(4)
    score = get_graph_similarity_score(emb1, emb2)
    
    assert isinstance(score, torch.Tensor), f"Score should be tensor, got {type(score)}"
    assert score > 0, f"Score should be positive, got {score}"
    
    # Test KCIT statistic
    n = 20
    Kx = torch.randn(n, n)
    Kx = Kx @ Kx.T  # Make positive semidefinite
    Ky = torch.randn(n, n) 
    Ky = Ky @ Ky.T
    Kz = torch.randn(n, n)
    Kz = Kz @ Kz.T
    
    embeddings = {'X': torch.randn(4), 'Y': torch.randn(4)}
    
    stat = compute_gi_kcit_statistic(Kx, Ky, Kz, embeddings, 'X', 'Y')
    assert isinstance(stat, float), f"Statistic should be float, got {type(stat)}"
    
    print("✓ gi_kernel tests passed")

def test_integration():
    """Test the full integration."""
    print("Testing full integration...")
    from data_loader import generate_synthetic_data, segment_time_series
    from gnn_embedder import generate_gnn_embeddings
    from skci_test import gi_skci_test
    
    # Generate small test data
    variables = ['X', 'Y', 'Z']
    true_graph = nx.DiGraph([('X', 'Y')])
    true_graph.add_nodes_from(variables)
    
    data = generate_synthetic_data(true_graph, num_samples=50, variables=variables, seed=42)
    segmented_data = segment_time_series(data, window_size=5, step=1)
    
    # Generate embeddings
    knowledge_edges = [('X', 'Y'), ('Y', 'Z')]
    embeddings = generate_gnn_embeddings(knowledge_edges, variables, embedding_dim=4, seed=42)
    
    # Test conditional independence test
    result = gi_skci_test(
        X=segmented_data['X'],
        Y=segmented_data['Y'],
        Z_list=[],  # Empty conditioning set
        var_names={'x': 'X', 'y': 'Y'},
        embeddings=embeddings,
        n_perms=10,  # Small number for testing
        seed=42
    )
    
    assert 'statistic' in result, "Result should contain 'statistic'"
    assert 'p_value' in result, "Result should contain 'p_value'"
    assert 0 <= result['p_value'] <= 1, f"P-value should be in [0,1], got {result['p_value']}"
    
    print("✓ Integration test passed")

if __name__ == "__main__":
    print("Running GI-SKCI tests...")
    print("=" * 50)
    
    try:
        test_data_loader()
        test_gnn_embedder()
        test_gi_kernel()
        test_integration()
        
        print("=" * 50)
        print("🎉 All tests passed! The GI-SKCI implementation is working correctly.")
        
    except Exception as e:
        print(f"❌ Test failed with error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)