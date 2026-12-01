import torch
import numpy as np
from sigkernel.sigkernel import sigkernel
from typing import Dict, List, Optional, Union
from tqdm import tqdm
from gi_kernel import compute_gi_kcit_statistic

def prepare_path(
    var_data: np.ndarray,
    cond_set_data: Optional[List[np.ndarray]] = None) -> torch.Tensor:
    """
    Prepares path data by concatenating a variable with its conditioning set.
    """
    if cond_set_data is None or len(cond_set_data) == 0:
        return torch.from_numpy(var_data).float()
    
    # Stack the main variable with all variables in the conditioning set
    all_data = [var_data] + cond_set_data
    concatenated_data = np.concatenate(all_data, axis=2)
    return torch.from_numpy(concatenated_data).float()

def gi_skci_test(
    X: np.ndarray,
    Y: np.ndarray,
    Z_list: List[np.ndarray],
    var_names: Dict[str, str],
    embeddings: Dict[str, torch.Tensor],
    alpha: float = 1.0,
    n_perms: int = 500,
    seed: int = 42) -> Dict[str, float]:
    """
    Performs the Graph-Informed Signature Kernel Conditional Independence Test.

    Args:
        X (np.ndarray): Data for variable X, shape (n_windows, window_size, 1).
        Y (np.ndarray): Data for variable Y, shape (n_windows, window_size, 1).
        Z_list (List[np.ndarray]): List of data arrays for variables in Z.
        var_names (Dict[str, str]): Maps {'x': name_x, 'y': name_y}.
        embeddings (Dict[str, torch.Tensor]): GNN embeddings for all variables.
        alpha (float): Hyperparameter for graph similarity score.
        n_perms (int): Number of permutations for the null distribution.
        seed (int): Random seed for permutation test.

    Returns:
        Dict[str, float]: A dictionary containing the test statistic and p-value.
    """
    # 1. Prepare paths for signature kernel
    # Path for X conditioned on Z
    path_x_z = prepare_path(X, Z_list)
    # Path for Y conditioned on Z
    path_y_z = prepare_path(Y, Z_list)
    # Path for Z itself (concatenate all Z variables)
    if Z_list and len(Z_list) > 0:
        if len(Z_list) == 1:
            path_z = torch.from_numpy(Z_list[0]).float()
        else:
            concatenated_z = np.concatenate(Z_list, axis=2)
            path_z = torch.from_numpy(concatenated_z).float()
    else:
        path_z = None

    # 2. Compute the required Gram matrices using the signature kernel
    Kx = sigkernel(path_x_z, path_x_z, dyadic_order=0)
    Ky = sigkernel(path_y_z, path_y_z, dyadic_order=0)
    
    if path_z is not None:
        Kz = sigkernel(path_z, path_z, dyadic_order=0)
    else:
        # If Z is empty, Kz is a zero matrix. Centering becomes standard centering.
        n_samples = X.shape[0]
        Kz = torch.zeros(n_samples, n_samples)

    # 3. Compute the original test statistic
    stat = compute_gi_kcit_statistic(
        Kx, Ky, Kz, embeddings, var_names['x'], var_names['y'], alpha
    )
    
    # 4. Perform permutation test to estimate p-value
    generator = torch.Generator().manual_seed(seed)
    perm_stats = []
    
    for _ in range(n_perms):
        # Permute Y's kernel matrix, which is equivalent to permuting Y's samples
        perm_indices = torch.randperm(Ky.shape[0], generator=generator)
        Ky_perm = Ky[perm_indices][:, perm_indices]
        
        perm_stat = compute_gi_kcit_statistic(
            Kx, Ky_perm, Kz, embeddings, var_names['x'], var_names['y'], alpha
        )
        perm_stats.append(perm_stat)
    
    p_value = (np.sum(np.array(perm_stats) >= stat) + 1) / (n_perms + 1)
    
    return {"statistic": stat, "p_value": p_value}