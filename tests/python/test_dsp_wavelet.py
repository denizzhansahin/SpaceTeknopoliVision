"""
SpaceTeknopoliVision - Planlama 10 Python DSP & Wavelet Stem 2.0 Test Suite.
Verifies:
1. Orthonormality and Parseval energy conservation of Haar DWT kernels.
2. STVAnisoStem 2.0 forward output and structural reparameterization equivalence (< 1e-5).
3. HomomorphicRetinexLayer illumination invariance under harsh lighting shifts (> 0.98 cosine sim).
4. PeronaMalikPDELayer edge preservation and noise attenuation.
5. SpectralFFTGate 2D RFFT2 stability, phase preservation, and autograd backward pass.
6. STVDifferentialWaveletStem end-to-end forward and backward pass.
7. Full STV-Net model reparameterization with native Wavelet Stem 2.0.
"""

import math
import unittest
import torch
import torch.nn as nn
import torch.nn.functional as F

from stv_net.config import STVNetConfig
from stv_net.model import STVNet
from stv_net.modules.aniso_stem import STVAnisoStem
from stv_net.modules.dsp_filters import (
    HomomorphicRetinexLayer,
    PeronaMalikPDELayer,
    SpectralFFTGate,
    OrthonormalHaarWaveletDownsample,
    STVDifferentialWaveletStem,
)


class TestDSPWaveletStem2(unittest.TestCase):

    def setUp(self):
        torch.manual_seed(42)

    def test_haar_orthonormality_and_energy_conservation(self):
        """
        Verifies that the 4 2x2 Haar kernels form an orthonormal basis:
        H^T * H = H * H^T = I_4, and energy is strictly preserved.
        """
        dwt = OrthonormalHaarWaveletDownsample(in_channels=1)
        kernels = dwt.haar_weights.squeeze(1).view(4, 4) # [4, 4]

        # Inner product matrix H * H^T
        inner_prod = torch.matmul(kernels, kernels.t())
        identity_4 = torch.eye(4)

        ortho_diff = torch.max(torch.abs(inner_prod - identity_4)).item()
        print(f"\n      [Haar DWT] Orthonormality Error: {ortho_diff:.2e} (Target: < 1e-6)")
        self.assertLess(ortho_diff, 1e-6)

        # Parseval Energy Conservation on non-overlapping 2x2 patches
        x = torch.randn(2, 1, 64, 64)
        subbands = dwt(x) # [2, 4, 32, 32]

        energy_in = torch.sum(x ** 2).item()
        energy_out = torch.sum(subbands ** 2).item()
        rel_energy_diff = abs(energy_in - energy_out) / energy_in
        print(f"      [Haar DWT] Energy Conservation Error: {rel_energy_diff:.2e} (Target: < 1e-5)")
        self.assertLess(rel_energy_diff, 1e-5)

    def test_wavelet_stem2_forward_and_reparameterization(self):
        """
        Verifies that STVAnisoStem 2.0 (native Wavelet DWT) produces exact H/4 x W/4 shapes
        and training vs fused inference output difference is < 1e-5.
        """
        stem = STVAnisoStem(in_channels=3, c1=16, c2=32, use_wavelet=True)
        stem.eval()

        x = torch.randn(2, 3, 128, 128)
        with torch.no_grad():
            y_train = stem(x)
            self.assertEqual(y_train.shape, (2, 32, 32, 32))

            stem.fuse_for_inference()
            y_fused = stem(x)
            self.assertEqual(y_fused.shape, (2, 32, 32, 32))

        diff = torch.max(torch.abs(y_train - y_fused)).item()
        print(f"      [Stem 2.0] Wavelet AnisoStem Reparameterization Max Diff: {diff:.2e} (Target: < 1e-5)")
        self.assertLess(diff, 1e-5)

    def test_homomorphic_retinex_illumination_invariance(self):
        """
        Verifies that HomomorphicRetinexLayer decouples multiplicative illumination,
        achieving > 0.98 cosine similarity between normal and harsh lighting conditions.
        """
        retinex = HomomorphicRetinexLayer(scales=(7, 15, 31))
        retinex.eval()

        B, C, H, W = 1, 3, 64, 64
        base_scene = torch.rand(B, C, H, W) * 0.5 + 0.25 # [0.25, 0.75]

        # Lighting ramp across x and y (3x multiplier across diagonal)
        y_coords = torch.linspace(0.5, 2.5, H).view(1, 1, H, 1)
        x_coords = torch.linspace(0.5, 2.5, W).view(1, 1, 1, W)
        lighting = y_coords * x_coords
        lighting = lighting / lighting.mean() # Preserve mean exposure

        harsh_scene = torch.clamp(base_scene * lighting, 0.01, 0.99)

        with torch.no_grad():
            refl_base = retinex(base_scene)
            refl_harsh = retinex(harsh_scene)

        # Flatten and compute cosine similarity
        v1 = refl_base.view(-1)
        v2 = refl_harsh.view(-1)
        cos_sim = F.cosine_similarity(v1.unsqueeze(0), v2.unsqueeze(0)).item()
        print(f"      [Retinex] Lighting Invariance Cosine Similarity: {cos_sim:.4f} (Target: > 0.98)")
        self.assertGreater(cos_sim, 0.98)

    def test_perona_malik_edge_preservation(self):
        """
        Verifies that PeronaMalikPDELayer smooths flat regions while maintaining step edge contrast.
        """
        pde = PeronaMalikPDELayer(num_steps=3, dt=0.15, kappa=0.08)
        pde.eval()

        # Step edge image: Left half 0.2, Right half 0.8 + noise
        img = torch.full((1, 1, 64, 64), 0.2)
        img[:, :, :, 32:] = 0.8
        noise = torch.randn_like(img) * 0.05
        noisy_img = img + noise

        with torch.no_grad():
            clean_img = pde(noisy_img)

        # Variance in left homogeneous region
        var_before = torch.var(noisy_img[:, :, 5:59, 5:27]).item()
        var_after = torch.var(clean_img[:, :, 5:59, 5:27]).item()
        self.assertLess(var_after, var_before * 0.75)

        # Edge contrast
        edge_contrast = (clean_img[:, :, 32, 34] - clean_img[:, :, 32, 30]).item()
        self.assertGreater(edge_contrast, 0.45)
        print(f"      [PDE] Flat Variance Before: {var_before:.4f} -> After: {var_after:.4f} | Contrast: {edge_contrast:.4f}")

    def test_spectral_fft_gate_stability(self):
        """
        Verifies 2D RFFT2 SpectralFFTGate output dimensions, numeric stability,
        and backward gradient propagation through complex numbers.
        """
        gate = SpectralFFTGate(channels=3)
        x = torch.randn(2, 3, 64, 64, requires_grad=True)

        out = gate(x)
        self.assertEqual(out.shape, (2, 3, 64, 64))
        self.assertFalse(torch.isnan(out).any())

        loss = out.sum()
        loss.backward()
        self.assertIsNotNone(x.grad)
        self.assertFalse(torch.isnan(x.grad).any())
        print("      [Spectral Gate] Forward + Backward autograd check OK")

    def test_differential_wavelet_stem_forward_backward(self):
        """
        Verifies full STVDifferentialWaveletStem integration.
        """
        stem = STVDifferentialWaveletStem(in_channels=3, stem_channels=32)
        x = torch.rand(2, 3, 64, 64, requires_grad=True)

        out = stem(x)
        self.assertEqual(out.shape, (2, 32, 32, 32))
        self.assertFalse(torch.isnan(out).any())

        loss = out.mean()
        loss.backward()
        self.assertIsNotNone(x.grad)
        print("      [Differential Wavelet Stem] Full forward/backward check OK")

    def test_full_model_native_wavelet_stem_reparameterization(self):
        """
        Verifies full STV-Net model re-parameterization with native Wavelet Stem 2.0 active.
        """
        model = STVNet.build("nano", num_obj_classes=2, num_segm_classes=2)
        self.assertTrue(model.config.use_wavelet_stem)
        model.eval()

        x = torch.randn(1, 3, 128, 128)
        with torch.no_grad():
            out_train = model(x)
            model.fuse_for_inference()
            out_fused = model(x)

        box_diff = torch.max(torch.abs(out_train.pred_boxes - out_fused.pred_boxes)).item()
        obj_diff = torch.max(torch.abs(out_train.pred_obj_logits - out_fused.pred_obj_logits)).item()
        mask_diff = torch.max(torch.abs(out_train.pred_masks - out_fused.pred_masks)).item()

        print(f"      [STV-Net 2.0] Box Diff: {box_diff:.2e} | Obj Logit Diff: {obj_diff:.2e} | Mask Diff: {mask_diff:.2e}")
        self.assertLess(box_diff, 1e-4)
        self.assertLess(obj_diff, 1e-4)
        self.assertLess(mask_diff, 1e-4)


if __name__ == "__main__":
    unittest.main()
