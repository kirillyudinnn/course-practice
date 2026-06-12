import torch
import torch.nn.functional as F


def elsa_loss(
    X: torch.Tensor,
    A: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    ELSA-based reconstruction loss from Eq. (2) of the beeFormer paper.

    Computes:
        X_pred = X @ (A @ A^T - I)  =  X @ A @ A^T - X
        L = MSE( norm(X), norm(X_pred) )

    The diagonal is implicitly zeroed by the -I term: since the ELSA weight
    matrix is W = A @ A^T with diag(W) = 0 enforced by subtracting X (which
    corresponds to the identity contribution), the model cannot trivially
    reconstruct X by returning the input unchanged.

    Args:
        X:  user-item interaction sub-matrix, shape (batch_users, m)
        A:  item embeddings matrix,           shape (m, d)

    Returns:
        loss:   scalar loss tensor (MSE between L2-normalised vectors)
        X_pred: predicted interactions,       shape (batch_users, m)
    """
    X_pred = X @ A @ A.T - X  # equivalent to X @ (A @ A^T - I)

    loss = F.mse_loss(
        F.normalize(X, p=2, dim=1),
        F.normalize(X_pred, p=2, dim=1),
    )
    return loss, X_pred
