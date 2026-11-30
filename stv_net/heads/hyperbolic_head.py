"""
SpaceTeknopoliVision (STV) - Hyperbolic Poincaré Manifold Classification Head.
Maps query features to the Poincare ball and computes hyperbolic distances to class prototypes.
Supports hierarchical tree-structured embeddings and Few-Shot taxonomic learning.
"""

from typing import Tuple, Dict, Any, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F


class STVHyperbolicHead(nn.Module):
    """
    Hyperbolic Embedding Classifier for Hierarchical Agro-Defect and Feature Learning.
    Projects Euclidean features to Poincare ball B^d and classifies via geodesic distance to prototypes.
    """
    def __init__(self, in_features: int, num_classes: int, embedding_dim: int = 32, curvature: float = 1.0):
        super().__init__()
        self.in_features = in_features
        self.num_classes = num_classes
        self.embedding_dim = embedding_dim
        self.c = curvature

        self.proj = nn.Linear(in_features, embedding_dim)
        # Class prototypes in Poincare ball
        self.prototypes = nn.Parameter(torch.randn(num_classes, embedding_dim) * 0.05)

    def _exp_map_zero(self, v: torch.Tensor) -> torch.Tensor:
        sqrt_c = float(self.c) ** 0.5
        v_norm = torch.linalg.norm(v, dim=-1, keepdim=True).clamp(min=1e-8)
        scale = torch.tanh(sqrt_c * v_norm) / (sqrt_c * v_norm)
        out = scale * v
        # Clamp strictly inside interior: ||x|| < (1 - 1e-5) / sqrt(c)
        max_norm = (1.0 - 1e-5) / sqrt_c
        out_norm = torch.linalg.norm(out, dim=-1, keepdim=True)
        return torch.where(out_norm > max_norm, out * (max_norm / out_norm), out)

    def _poincare_distance(self, u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """
        Calculates hyperbolic distance matrix between u [N, D] and v [K, D].
        """
        sqrt_c = float(self.c) ** 0.5
        u_exp = u.unsqueeze(1)  # [N, 1, D]
        v_exp = v.unsqueeze(0)  # [1, K, D]

        u2 = torch.sum(u_exp ** 2, dim=-1, keepdim=True)
        v2 = torch.sum(v_exp ** 2, dim=-1, keepdim=True)

        diff2 = torch.sum((u_exp - v_exp) ** 2, dim=-1, keepdim=True)
        denom = (1.0 - self.c * u2) * (1.0 - self.c * v2)
        denom = denom.clamp(min=1e-7)

        delta = (2.0 * self.c * diff2 / denom).clamp(min=0.0)
        # Numerically stable identity: acosh(1 + delta) = 2 * asinh(sqrt(delta / 2))
        dist = (2.0 / sqrt_c) * torch.asinh(torch.sqrt(delta / 2.0 + 1e-12))
        return dist.squeeze(-1)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Args:
            x: [B, N, C] or [B, C, H, W]
        Returns:
            Dictionary with 'embeddings', 'logits' (-distances), and 'distances'
        """
        if x.dim() == 4:
            x = x.permute(0, 2, 3, 1)

        v_tangent = self.proj(x)
        embeddings = self._exp_map_zero(v_tangent)  # [..., D]
        flat_emb = embeddings.reshape(-1, self.embedding_dim)

        # Distances to prototypes: [B*N, K]
        proto_ball = self._exp_map_zero(self.prototypes)
        dists = self._poincare_distance(flat_emb, proto_ball)
        logits = -dists.reshape(*embeddings.shape[:-1], self.num_classes)

        return {
            "embeddings": embeddings,
            "logits": logits,
            "distances": dists.reshape(*embeddings.shape[:-1], self.num_classes)
        }
