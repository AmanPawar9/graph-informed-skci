import pandas as pd
import numpy as np
import networkx as nx
from sklearn.preprocessing import StandardScaler
from typing import List, Dict, Tuple

def generate_synthetic_data(
    graph: nx.DiGraph,
    num_samples: int,
    variables: List[str],
    lag: int = 1,
    noise_std: float = 0.1,
    seed: int = 42) -> pd.DataFrame:
    """
    Generates synthetic multivariate time-series data based on a VAR model
    defined by a causal graph.

    Args:
        graph (nx.DiGraph): The ground-truth causal graph.
        num_samples (int): The number of time points to generate.
        variables (List[str]): List of variable names.
        lag (int): The time lag for causal effects.
        noise_std (float): Standard deviation of the Gaussian noise.
        seed (int): Random seed for reproducibility.

    Returns:
        pd.DataFrame: A DataFrame containing the generated time-series data.
    """
    np.random.seed(seed)
    data = pd.DataFrame(np.random.randn(num_samples, len(variables)) * noise_std, columns=variables)
    
    # Generate random coefficients for causal links
    coeffs = {edge: np.random.uniform(0.3, 0.7) for edge in graph.edges()}

    # Generate data based on the causal structure (VAR model)
    for i in range(lag, num_samples):
        for var in variables:
            # Add autoregressive component
            data.loc[i, var] += 0.5 * data.loc[i - lag, var]
            
            # Add effects from parent nodes
            for parent in graph.predecessors(var):
                if (parent, var) in coeffs:
                    data.loc[i, var] += coeffs[(parent, var)] * data.loc[i - lag, parent]
    
    # Scale the data
    scaler = StandardScaler()
    scaled_data = scaler.fit_transform(data)
    
    return pd.DataFrame(scaled_data, columns=variables)

def segment_time_series(
    data: pd.DataFrame, 
    window_size: int, 
    step: int = 1) -> Dict[str, np.ndarray]:
    """
    Segments time-series data into overlapping windows (paths).

    Args:
        data (pd.DataFrame): The input time-series data.
        window_size (int): The length of each segment/window.
        step (int): The step size to move the window.

    Returns:
        Dict[str, np.ndarray]: A dictionary where keys are variable names and
                               values are numpy arrays of shape 
                               (num_windows, window_size, 1).
    """
    segmented_data = {}
    num_windows = (len(data) - window_size) // step + 1
    
    for col in data.columns:
        windows = np.array([
            data[col].iloc[i * step : i * step + window_size].values
            for i in range(num_windows)
        ])
        segmented_data[col] = windows.reshape(num_windows, window_size, 1)
        
    return segmented_data