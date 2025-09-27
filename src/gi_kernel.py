import torch
import torch.nn.functional as F
from sigkernel.sigkernel import sigkernel
from typing import Dict

def get_graph_similarity_score(
    emb1: torch.Tensor,
    emb2: torch.Tensor,
    alpha: float = 1.0) -> torch.Tensor:
    """
    Computes a similarity score between two embeddings.

    Args:
        emb1 (torch.Tensor): The first embedding vector.
        emb2 (torch.Tensor): The second embedding vector.
        alpha (float): A hyperparameter to scale the similarity.

    Returns:
        torch.Tensor: A scalar similarity score.
    """
    cosine_sim = F.cosine_similarity(emb1.unsqueeze(0), emb2.unsqueeze(0))
    # Clip to avoid potential numerical issues with exp
    score = torch.exp(alpha * torch.clamp(cosine_sim, -1.0, 1.0))
    return score

def compute_gi_kcit_statistic(
    Kx: torch.Tensor,
    Ky: torch.Tensor,
    Kz: torch.Tensor,
    embeddings: Dict[str, torch.Tensor],
    var_x: str,
    var_y: str,
    alpha: float = 1.0,
    reg: float = 1e-5) -> float:
    """
    Computes the Graph-Informed Kernel Conditional Independence Test statistic.

    The statistic is T_GI = s(e_X, e_Y) * Tr(K_{X|Z} @ K_{Y|Z}), where K_{U|Z}
    is the kernel matrix for U centered with respect to Z.

    Args:
        Kx (torch.Tensor): Gram matrix for paths (X, Z).
        Ky (torch.Tensor): Gram matrix for paths (Y, Z).
        Kz (torch.Tensor): Gram matrix for paths of Z.
        embeddings (Dict[str, torch.Tensor]): Dictionary of GNN embeddings.
        var_x (str): Name of the X variable.
        var_y (str): Name of the Y variable.
        alpha (float): Hyperparameter for the graph similarity score.
        reg (float): Regularization parameter for matrix inversion.

    Returns:
        float: The computed test statistic.
    """
    n = Kx.shape[0]
    I = torch.eye(n, device=Kx.device)

    # Centering matrix R_Z = I - K_Z @ (K_Z + reg*I)^-1
    Rz = I - Kz @ torch.linalg.inv(Kz + reg * I)

    # Center Kx and Ky with respect to Kz
    Kx_c = Rz @ Kx @ Rz
    Ky_c = Rz @ Ky @ Rz

    # Compute the standard KCIT statistic
    kcit_stat = torch.trace(Kx_c @ Ky_c)

    # Get the graph-informed similarity score
    emb_x = embeddings[var_x]
    emb_y = embeddings[var_y]
    graph_score = get_graph_similarity_score(emb_x, emb_y, alpha)

    # Return the product
    return (graph_score * kcit_stat).item()