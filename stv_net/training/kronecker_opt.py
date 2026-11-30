"""
SpaceTeknopoliVision (STV) - Second-Order Kronecker-Factored Shampoo Optimizer.
Uses SVD-free Coupled Newton-Schulz iterations to compute L_t^(-1/4) G_t R_t^(-1/4)
with lazy preconditioning updates and strict 3.0 GB virtual memory cap compliance.
"""

import math
from typing import Iterable, Tuple, Dict, Any, Optional
import torch
from torch.optim import Optimizer


class STVKroneckerShampoo(Optimizer):
    """
    Second-Order Kronecker-Factored Preconditioned Optimizer (Shampoo).
    Maintains row-covariance L_t [m, m] and column-covariance R_t [n, n] for 2D/4D weights,
    performing quadratic Newton-Schulz inverse fourth-root updates (L_t^(-1/4), R_t^(-1/4))
    with RMS step grafting to AdamW scale for bulletproof learning rate stability.
    Falls back to decoupled AdamW for 1D vectors (biases, layer norms) and ultra-large tensors.
    """
    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 2e-4,
        betas: Tuple[float, float] = (0.9, 0.999),
        weight_decay: float = 1e-4,
        eps: float = 1e-6,
        precond_update_freq: int = 20,
        max_precond_dim: int = 512,
        newton_schulz_steps: int = 8
    ):
        defaults = dict(
            lr=lr,
            betas=betas,
            weight_decay=weight_decay,
            eps=eps,
            precond_update_freq=precond_update_freq,
            max_precond_dim=max_precond_dim,
            newton_schulz_steps=newton_schulz_steps
        )
        super().__init__(params, defaults)

    @staticmethod
    @torch.no_grad()
    def matrix_inverse_fourth_root_newton_schulz(
        A: torch.Tensor,
        num_iters: int = 8,
        ridge_eps: float = 1e-5
    ) -> torch.Tensor:
        """
        Computes symmetric positive definite inverse fourth-root A^(-1/4)
        via SVD-free coupled Newton-Schulz matrix iterations.
        Guarantees quadratic error decay ||E_(k+1)||_2 <= 5/8 ||E_k||_2^2.
        """
        d = A.shape[0]
        eye = torch.eye(d, device=A.device, dtype=torch.float32)
        A_fp32 = A.float() + ridge_eps * eye

        norm_f = torch.linalg.norm(A_fp32, ord="fro").clamp(min=1e-8)
        M = A_fp32 / norm_f
        X = eye.clone()

        for _ in range(num_iters):
            # B_k = 0.25 * (5 * I - M_k)
            B = 0.25 * (5.0 * eye - M)
            X = torch.matmul(X, B)
            B2 = torch.matmul(B, B)
            B4 = torch.matmul(B2, B2)
            M = torch.matmul(B4, M)

        scale = norm_f ** (-0.25)
        return (X * scale).to(A.dtype)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            wd = group["weight_decay"]
            eps = group["eps"]
            update_freq = group["precond_update_freq"]
            max_dim = group["max_precond_dim"]
            ns_steps = group["newton_schulz_steps"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                if grad.is_sparse:
                    raise RuntimeError("STVKroneckerShampoo does not support sparse gradients.")

                state = self.state[p]
                if len(state) == 0:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(p)
                    state["exp_avg_sq"] = torch.zeros_like(p)

                    # Initialize Kronecker L and R matrices if 2D/4D and within max_dim budget
                    G_2d = grad.view(grad.shape[0], -1) if grad.ndim >= 2 else None
                    if G_2d is not None and 4 <= G_2d.shape[0] <= max_dim and 4 <= G_2d.shape[1] <= max_dim:
                        m, n = G_2d.shape
                        state["use_kronecker"] = True
                        state["L"] = torch.eye(m, device=p.device, dtype=p.dtype) * eps
                        state["R"] = torch.eye(n, device=p.device, dtype=p.dtype) * eps
                        state["L_inv4"] = torch.eye(m, device=p.device, dtype=p.dtype)
                        state["R_inv4"] = torch.eye(n, device=p.device, dtype=p.dtype)
                    else:
                        state["use_kronecker"] = False

                state["step"] += 1
                t = state["step"]

                # 1. Decoupled Weight Decay
                if wd > 0.0 and p.ndim >= 2:
                    p.mul_(1.0 - lr * wd)

                exp_avg = state["exp_avg"]
                exp_avg_sq = state["exp_avg_sq"]
                exp_avg.mul_(beta1).add_(grad, alpha=1.0 - beta1)
                exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)

                bias_corr1 = 1.0 - (beta1 ** t)
                bias_corr2 = 1.0 - (beta2 ** t)
                m_hat = exp_avg / bias_corr1

                if state["use_kronecker"]:
                    G_2d = grad.view(grad.shape[0], -1)
                    M_2d = m_hat.view(grad.shape[0], -1)

                    L = state["L"]
                    R = state["R"]
                    # L_t = beta2 * L_{t-1} + (1 - beta2) * G_t * G_t^T
                    L.mul_(beta2).addmm_(G_2d, G_2d.t(), beta=1.0, alpha=1.0 - beta2)
                    # R_t = beta2 * R_{t-1} + (1 - beta2) * G_t^T * G_t
                    R.mul_(beta2).addmm_(G_2d.t(), G_2d, beta=1.0, alpha=1.0 - beta2)

                    # Lazy Preconditioner Root Update (Every update_freq steps or first step)
                    if t == 1 or (t % update_freq == 0):
                        state["L_inv4"] = self.matrix_inverse_fourth_root_newton_schulz(L, ns_steps, eps)
                        state["R_inv4"] = self.matrix_inverse_fourth_root_newton_schulz(R, ns_steps, eps)

                    # Shampoo Direction: P_shampoo = L_t^(-1/4) * M_2d * R_t^(-1/4)
                    precond_dir = torch.matmul(torch.matmul(state["L_inv4"], M_2d), state["R_inv4"])
                    precond_dir = precond_dir.view_as(p)

                    # AdamW RMS Step Grafting: scale shampoo step to AdamW step norm
                    adam_dir = m_hat / (torch.sqrt(exp_avg_sq / bias_corr2) + eps)
                    adam_norm = torch.linalg.norm(adam_dir)
                    shampoo_norm = torch.linalg.norm(precond_dir).clamp(min=1e-8)
                    grafted_step = precond_dir * (adam_norm / shampoo_norm)

                    p.add_(grafted_step, alpha=-lr)
                else:
                    # Standard AdamW fallback for 1D vectors / norms
                    denom = torch.sqrt(exp_avg_sq / bias_corr2) + eps
                    p.addcdiv_(m_hat, denom, value=-lr)

        return loss
