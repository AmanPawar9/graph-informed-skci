"""
Simple example script demonstrating the GI-SKCI algorithm.

This script provides a minimal working example of the Graph-Informed 
Signature Kernel Conditional Independence test for causal discovery.
"""
import sys
import os
import numpy as np
import networkx as nx
import torch
import matplotlib.pyplot as plt

# Add src directory to path for imports
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

def main():
    print("🚀 Graph-Informed SKCI Example")
    print("=" * 50)
    
    # Set random seeds for reproducibility
    np.random.seed(42)
    torch.manual_seed(42)
    
    try:
        # Import modules
        from data_loader import generate_synthetic_data, segment_time_series
        from gnn_embedder import generate_gnn_embeddings
        from skci_test import gi_skci_test
        from pc_algorithm import pc_algorithm
        
        print("✓ Successfully imported all modules")
        
        # 1. Define variables and true causal structure
        variables = ['Temperature', 'HeartRate', 'BloodPressure', 'Oxygen']
        true_causal_graph = nx.DiGraph([
            ('Temperature', 'HeartRate'),
            ('HeartRate', 'BloodPressure')
        ])
        true_causal_graph.add_nodes_from(variables)
        
        print(f"✓ True causal structure: {list(true_causal_graph.edges())}")
        
        # 2. Generate synthetic time-series data
        print("\n📊 Generating synthetic data...")
        raw_data = generate_synthetic_data(
            graph=true_causal_graph,
            num_samples=500,  # Smaller dataset for faster execution
            variables=variables,
            seed=42
        )
        
        segmented_data = segment_time_series(raw_data, window_size=10, step=1)
        print(f"✓ Generated {raw_data.shape[0]} time steps")
        print(f"✓ Created {segmented_data[variables[0]].shape[0]} path segments")
        
        # 3. Define knowledge graph (includes true edges + some additional info)
        knowledge_graph_edges = [
            ('Temperature', 'HeartRate'),      # True edge
            ('HeartRate', 'BloodPressure'),    # True edge  
            ('HeartRate', 'Oxygen')            # Additional plausible but spurious edge
        ]
        
        print(f"\n🧠 Knowledge graph edges: {knowledge_graph_edges}")
        
        # 4. Generate GNN embeddings
        print("\n🔗 Generating GNN embeddings...")
        embeddings = generate_gnn_embeddings(
            knowledge_graph_edges,
            variables,
            embedding_dim=8,
            seed=42
        )
        
        print("✓ Generated embeddings for all variables")
        
        # 5. Run causal discovery with PC algorithm
        print("\n🔍 Running PC algorithm with GI-SKCI test...")
        print("   (This may take a moment...)")
        
        discovered_graph = pc_algorithm(
            data=segmented_data,
            ci_test=gi_skci_test,
            embeddings=embeddings,
            alpha=0.10,  # Slightly higher threshold for stability
            max_cond_set_size=1,  # Smaller for faster execution
            verbose=False  # Reduce output
        )
        
        print("✓ Causal discovery complete!")
        
        # 6. Compare results
        print("\n📈 Results:")
        print(f"   True edges:       {list(true_causal_graph.edges())}")
        print(f"   Discovered edges: {list(discovered_graph.edges())}")
        
        # Calculate basic performance metrics
        true_edges = set(true_causal_graph.edges())
        discovered_edges = set(discovered_graph.edges())
        
        if true_edges:
            precision = len(true_edges.intersection(discovered_edges)) / max(len(discovered_edges), 1)
            recall = len(true_edges.intersection(discovered_edges)) / len(true_edges)
            print(f"   Precision:        {precision:.2f}")
            print(f"   Recall:           {recall:.2f}")
        
        # 7. Simple visualization (optional)
        try:
            print("\n🎨 Creating visualization...")
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
            
            pos = nx.spring_layout(true_causal_graph, seed=42)
            
            # Plot true graph
            nx.draw(true_causal_graph, pos, ax=ax1, with_labels=True, 
                   node_color='lightblue', node_size=1000, font_size=8,
                   arrows=True, arrowsize=20)
            ax1.set_title("True Causal Graph")
            
            # Plot discovered graph  
            nx.draw(discovered_graph, pos, ax=ax2, with_labels=True,
                   node_color='lightcoral', node_size=1000, font_size=8,
                   arrows=True, arrowsize=20)
            ax2.set_title("Discovered Graph")
            
            plt.tight_layout()
            plt.savefig('gi_skci_results.png', dpi=150, bbox_inches='tight')
            print("✓ Saved visualization as 'gi_skci_results.png'")
            
        except Exception as e:
            print(f"⚠ Visualization failed (non-critical): {e}")
        
        print("\n🎉 Example completed successfully!")
        print("\nNext steps:")
        print("- Try adjusting parameters (alpha, max_cond_set_size)")
        print("- Run the full demo in notebooks/demo.ipynb")  
        print("- Experiment with your own data and knowledge graphs")
        
    except ImportError as e:
        print(f"❌ Import error: {e}")
        print("Make sure all dependencies are installed: pip install -r requirements.txt")
    except Exception as e:
        print(f"❌ Error during execution: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()