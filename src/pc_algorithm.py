import torch
import networkx as nx
from itertools import combinations, permutations
from typing import Dict, Callable, Any
from tqdm import tqdm

def pc_algorithm(
    data: Dict[str, any],
    ci_test: Callable[..., Dict[str, float]],
    embeddings: Dict[str, torch.Tensor],
    alpha: float = 0.05,
    max_cond_set_size: int = 3,
    verbose: bool = True) -> nx.DiGraph:
    """
    Implements a simplified PC algorithm for causal discovery.

    Args:
        data (Dict[str, any]): Dictionary of segmented time-series data for each variable.
        ci_test (Callable): The conditional independence test function to use.
        embeddings (Dict[str, torch.Tensor]): GNN embeddings for variables.
        alpha (float): Significance level for the CI test.
        max_cond_set_size (int): Maximum size of the conditioning set to consider.
        verbose (bool): Whether to print progress information.

    Returns:
        nx.DiGraph: The discovered causal graph.
    """
    variables = list(data.keys())
    
    # Step 0: Start with a fully connected undirected graph
    graph = nx.complete_graph(variables, create_using=nx.Graph)
    separating_sets = {}

    # Step 1: Edge Removal
    for d in range(max_cond_set_size + 1):
        if verbose:
            print(f"--- Checking conditioning sets of size {d} ---")
        edges_to_remove = []
        
        for u, v in tqdm(list(graph.edges()), desc=f"Level {d}"):
            neighbors_u = list(graph.neighbors(u))
            if v in neighbors_u:
                neighbors_u.remove(v)
            
            if len(neighbors_u) < d:
                continue

            found_separating_set = False
            for S in combinations(neighbors_u, d):
                # Perform the GI-SKCI test
                test_result = ci_test(
                    X=data[u], Y=data[v], Z_list=[data[z] for z in S],
                    var_names={'x': u, 'y': v},
                    embeddings=embeddings
                )
                
                if test_result['p_value'] > alpha:
                    edges_to_remove.append((u, v))
                    separating_sets[(u, v)] = S
                    separating_sets[(v, u)] = S
                    found_separating_set = True
                    break  # Move to the next edge
            
            if found_separating_set:
                continue
        
        graph.remove_edges_from(edges_to_remove)
        
        # If no edges remain, break early
        if len(graph.edges()) == 0:
            break

    # Step 2: Convert to directed graph (start with undirected edges as bidirectional)
    dag = nx.DiGraph()
    dag.add_nodes_from(variables)
    for u, v in graph.edges():
        dag.add_edge(u, v)
        dag.add_edge(v, u)
    
    # Step 3: Orient V-structures (colliders)
    for u in variables:
        for v in variables:
            for w in variables:
                if u != v and v != w and u != w:
                    # Check for an unshielded triple u-w-v where u and v are not adjacent
                    if (dag.has_edge(u, w) and dag.has_edge(v, w) and 
                        not graph.has_edge(u, v)):
                        sep_set = separating_sets.get((u, v), separating_sets.get((v, u), None))
                        if sep_set is not None and w not in sep_set:
                            # Orient as u -> w <- v (remove reverse edges)
                            if dag.has_edge(w, u):
                                dag.remove_edge(w, u)
                            if dag.has_edge(w, v):
                                dag.remove_edge(w, v)

    # Step 4: Apply additional orientation rules to avoid cycles and new v-structures
    changed = True
    iteration = 0
    max_iterations = 10  # Prevent infinite loops
    
    while changed and iteration < max_iterations:
        changed = False
        iteration += 1
        
        # Rule 1: If u -> w and w-v, and u and v are not adjacent, then orient w -> v
        for u, w in list(dag.edges()):
            if dag.has_edge(w, u):  # Skip if bidirectional
                continue
            for v in variables:
                if (v != u and v != w and 
                    dag.has_edge(w, v) and dag.has_edge(v, w) and  # w-v is undirected
                    not graph.has_edge(u, v)):  # u and v are not adjacent
                    dag.remove_edge(v, w)  # Orient as w -> v
                    changed = True
        
        # Rule 2: If u -> w -> v and u-v, then orient u -> v
        for u, w in list(dag.edges()):
            if dag.has_edge(w, u):  # Skip if bidirectional
                continue
            for v in variables:
                if (v != u and v != w and 
                    dag.has_edge(w, v) and not dag.has_edge(v, w) and  # w -> v
                    dag.has_edge(u, v) and dag.has_edge(v, u)):  # u-v is undirected
                    dag.remove_edge(v, u)  # Orient as u -> v
                    changed = True
    
    return dag