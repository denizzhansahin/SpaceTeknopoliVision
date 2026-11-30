"""
SpaceTeknopoliVision-Net (STV-Net) Configuration and Compound Scaling Laws.

Pure C++ and PyTorch compliant dual specification.
Zero external heavy dependencies.
"""

from dataclasses import dataclass, field
from typing import List, Tuple, Optional
import math


@dataclass
class STVNetConfig:
    """
    Configuration parameters for STV-Net architecture.
    Supports dynamic resolution (32x multiples) and unlimited/dynamic class counts.
    """
    variant: str = "nano"
    
    # Dynamic Class Counts (Configurable at runtime)
    num_obj_classes: int = 2        # e.g., mahonya, snail (or unlimited N)
    num_segm_classes: int = 2       # e.g., diseased_leaf, healthy_leaf
    enable_segm: bool = True        # If False, disables Katman 7B (Mask Head) for pure detection
    
    # Base Channels and Stage Depths
    base_channels: List[int] = field(default_factory=lambda: [64, 128, 256, 512, 512])
    base_depths: List[int] = field(default_factory=lambda: [2, 2, 4, 2]) # [L2, L3, L4, L5] - 20% shallower for high speed & regularization
    
    # Compound Scaling Multipliers
    width_mult: float = 0.25        # alpha
    depth_mult: float = 0.34        # beta
    
    # Neck and Mask Prototype Channels
    neck_channels: int = 64         # C_neck (d_model in Transformer & BiFPN)
    proto_channels: int = 16        # C_proto in High-Res Mask Space
    dyn_conv_channels: int = 8      # C_dyn hidden channels in dynamic mask conv
    
    # Decoder & Query Settings
    num_queries: int = 100          # Q object queries
    decoder_depth: int = 2          # D_dec layers of Deformable Cross-Attention
    num_deform_heads: int = 4       # M attention heads
    num_deform_points: int = 4      # K sampling points per head per level
    
    # DropPath (Stochastic Depth)
    drop_path_rate: float = 0.05
    
    # Planlama 10: Wavelet & DSP Stem Configuration (Native Default: True for Wavelet)
    use_wavelet_stem: bool = True
    use_dsp_stem: bool = False
    use_cdn: bool = True            # Contrastive Denoising during training (zero inference cost)

    # STVNet v3 (RepConv + Pruned-P5 BiFPN-Lite + NMS-Free DualAssignHead)
    arch_version: str = "v2"        # "v2" (Deformable Transformer) or "v3" (RepConv NMS-Free)
    reg_max: int = 16               # DFL bins per box edge (v3)
    p2_residual: bool = True        # High-res P2->P3 small-object edge injection (v3)
    p2_spd: bool = False            # Lossless 2x2 Space-to-Depth P2->P3 projection (v3 Unified)
    lite_neck: bool = False         # Depthwise-Separable BiFPN smoothing for low-latency CPU/Edge
    dw_cls_head: bool = False       # Depthwise-Separable classification tower in DualAssignHead
    head_channels: Optional[int] = None  # Explicit head intermediate width override (e.g. 48 for Nano v3)
    o2o_grad_scale: float = 0.25    # Soft gradient flow from o2o head into Neck features (0.0 = detached)
    custom_channels: Optional[List[int]] = None
    custom_depths: Optional[List[int]] = None

    # Calculated / Derived Properties
    channels: List[int] = field(default_factory=list)
    depths: List[int] = field(default_factory=list)

    def __post_init__(self):
        self._apply_scaling()

    def _apply_scaling(self):
        if self.custom_channels is not None:
            self.channels = [int(c) for c in self.custom_channels]
        else:
            # 16-byte SIMD alignment rule: C_k = 16 * max(1, floor((alpha * C_base[k] + 8) / 16))
            self.channels = [
                16 * max(1, int(math.floor((self.width_mult * c_b + 8.0) / 16.0)))
                for c_b in self.base_channels
            ]

        if self.custom_depths is not None:
            self.depths = [int(d) for d in self.custom_depths]
        else:
            # Depth scaling rule: L_k = max(1, floor(beta * L_base[k] + 0.5))
            self.depths = [
                max(1, int(math.floor(self.depth_mult * l_b + 0.5)))
                for l_b in self.base_depths
            ]

    @classmethod
    def get_variant(
        cls,
        variant: str,
        num_obj_classes: int = 2,
        num_segm_classes: int = 2,
        enable_segm: bool = True,
        num_queries: Optional[int] = None,
        use_cdn: bool = True,
    ) -> "STVNetConfig":
        """
        Factory method for STV-Net compound variants.
        Standard aliases ('nano', 'small', 's', 'medium', 'm', etc.) default to the compact Base models.
        """
        v = variant.lower().replace("-", "_")
        cfg = cls._get_variant_raw(v, num_obj_classes, num_segm_classes, enable_segm)
        if num_queries is not None and int(num_queries) > 0:
            cfg.num_queries = int(num_queries)
        cfg.use_cdn = bool(use_cdn)
        return cfg

    @classmethod
    def _get_variant_raw(cls, v: str, num_obj_classes: int, num_segm_classes: int, enable_segm: bool) -> "STVNetConfig":

        # ---------------------------------------------------------------------
        # 1. Compact Baseline Variants (Default - Fast, Lean, Anti-Overfitting)
        # ---------------------------------------------------------------------
        if v in ("nano", "n", "nano_base"):
            return cls(
                variant="nano",
                width_mult=0.25,
                depth_mult=0.34,
                neck_channels=64,
                proto_channels=16,
                num_queries=100,
                decoder_depth=2,
                num_deform_heads=4,
                num_obj_classes=num_obj_classes,
                num_segm_classes=num_segm_classes,
                enable_segm=enable_segm,
            )
        elif v in ("micro", "micro_base"):
            return cls(
                variant="micro",
                width_mult=0.375,
                depth_mult=0.50,
                neck_channels=96,
                proto_channels=24,
                num_queries=150,
                decoder_depth=3,
                num_deform_heads=4,
                num_obj_classes=num_obj_classes,
                num_segm_classes=num_segm_classes,
                enable_segm=enable_segm,
            )
        elif v in ("small", "s", "small_base", "small_v1"):
            return cls(
                variant="small",
                width_mult=0.50,
                depth_mult=0.67,
                neck_channels=128,
                proto_channels=32,
                num_queries=300,
                decoder_depth=4,
                num_deform_heads=8,
                num_obj_classes=num_obj_classes,
                num_segm_classes=num_segm_classes,
                enable_segm=enable_segm,
            )
        elif v in ("medium", "m", "medium_base", "medium_v1"):
            return cls(
                variant="medium",
                width_mult=0.75,
                depth_mult=1.00,
                neck_channels=192,
                proto_channels=32,
                num_queries=300,
                decoder_depth=6,
                num_deform_heads=8,
                num_obj_classes=num_obj_classes,
                num_segm_classes=num_segm_classes,
                enable_segm=enable_segm,
            )
        elif v in ("large", "l", "large_base", "large_v1"):
            return cls(
                variant="large",
                width_mult=1.00,
                depth_mult=1.00,
                neck_channels=256,
                proto_channels=48,
                num_queries=300,
                decoder_depth=6,
                num_deform_heads=8,
                num_obj_classes=num_obj_classes,
                num_segm_classes=num_segm_classes,
                enable_segm=enable_segm,
            )
        elif v in ("xlarge", "x", "xlarge_base", "xlarge_v1"):
            return cls(
                variant="xlarge",
                width_mult=1.25,
                depth_mult=1.34,
                neck_channels=320,
                proto_channels=64,
                num_queries=500,
                decoder_depth=6,
                num_deform_heads=8,
                num_obj_classes=num_obj_classes,
                num_segm_classes=num_segm_classes,
                enable_segm=enable_segm,
            )

        # ---------------------------------------------------------------------
        # 2. Optional "Plus" Variants (Only when explicitly requested with +)
        # ---------------------------------------------------------------------
        elif v in ("nano_plus", "nano+", "n+"):
            return cls(
                variant="nano_plus",
                width_mult=0.28,
                depth_mult=0.34,
                neck_channels=80,
                proto_channels=16,
                num_queries=100,
                decoder_depth=3,
                num_deform_heads=4,
                num_obj_classes=num_obj_classes,
                num_segm_classes=num_segm_classes,
                enable_segm=enable_segm,
            )
        elif v in ("micro_plus", "micro+"):
            return cls(
                variant="micro_plus",
                width_mult=0.42,
                depth_mult=0.60,
                neck_channels=112,
                proto_channels=28,
                num_queries=150,
                decoder_depth=4,
                num_deform_heads=4,
                num_obj_classes=num_obj_classes,
                num_segm_classes=num_segm_classes,
                enable_segm=enable_segm,
            )
        elif v in ("small_plus", "small+", "s+"):
            return cls(
                variant="small_plus",
                width_mult=0.55,
                depth_mult=0.75,
                neck_channels=144,
                proto_channels=36,
                num_queries=300,
                decoder_depth=5,
                num_deform_heads=8,
                num_obj_classes=num_obj_classes,
                num_segm_classes=num_segm_classes,
                enable_segm=enable_segm,
            )
        elif v in ("medium_plus", "medium+", "m+"):
            return cls(
                variant="medium_plus",
                width_mult=0.83,
                depth_mult=1.14,
                neck_channels=224,
                proto_channels=40,
                num_queries=300,
                decoder_depth=7,
                num_deform_heads=8,
                num_obj_classes=num_obj_classes,
                num_segm_classes=num_segm_classes,
                enable_segm=enable_segm,
            )
        elif v in ("large_plus", "large+", "l+"):
            return cls(
                variant="large_plus",
                width_mult=1.10,
                depth_mult=1.20,
                neck_channels=288,
                proto_channels=56,
                num_queries=300,
                decoder_depth=7,
                num_deform_heads=8,
                num_obj_classes=num_obj_classes,
                num_segm_classes=num_segm_classes,
                enable_segm=enable_segm,
            )
        elif v in ("xlarge_plus", "xlarge+", "x+"):
            return cls(
                variant="xlarge_plus",
                width_mult=1.38,
                depth_mult=1.55,
                neck_channels=368,
                proto_channels=72,
                num_queries=500,
                decoder_depth=7,
                num_deform_heads=8,
                num_obj_classes=num_obj_classes,
                num_segm_classes=num_segm_classes,
                enable_segm=enable_segm,
            )
        # ---------------------------------------------------------------------
        # 3. STVNet v3 Ultra-Fast NMS-Free RepConv Variants (P5 Pruned)
        # ---------------------------------------------------------------------
        elif v in ("nano_v3", "n_v3", "n3", "v3_nano"):
            return cls(
                variant="nano_v3",
                arch_version="v3",
                custom_channels=[16, 32, 64, 128, 192],
                custom_depths=[1, 2, 2, 1],
                neck_channels=64,
                num_queries=300,
                reg_max=16,
                p2_residual=True,
                p2_spd=True,
                lite_neck=True,
                dw_cls_head=True,
                head_channels=48,
                num_obj_classes=num_obj_classes,
                num_segm_classes=num_segm_classes,
                enable_segm=False,
                use_cdn=False,
            )
        elif v in ("small_v3", "s_v3", "s3", "v3_small", "v3_s"):
            return cls(
                variant="small_v3",
                arch_version="v3",
                custom_channels=[32, 64, 128, 256, 320],
                custom_depths=[2, 3, 3, 2],
                neck_channels=128,
                num_queries=300,
                reg_max=16,
                p2_residual=True,
                p2_spd=True,
                lite_neck=True,
                dw_cls_head=True,
                head_channels=64,
                o2o_grad_scale=0.25,
                num_obj_classes=num_obj_classes,
                num_segm_classes=num_segm_classes,
                enable_segm=False,
                use_cdn=False,
            )
        elif v in ("medium_v3", "m_v3", "m3", "v3_medium", "v3_m"):
            return cls(
                variant="medium_v3",
                arch_version="v3",
                custom_channels=[48, 96, 192, 320, 416],
                custom_depths=[2, 4, 4, 2],
                neck_channels=192,
                num_queries=300,
                reg_max=16,
                p2_residual=True,
                p2_spd=True,
                lite_neck=True,
                dw_cls_head=True,
                head_channels=64,
                o2o_grad_scale=0.25,
                num_obj_classes=num_obj_classes,
                num_segm_classes=num_segm_classes,
                enable_segm=False,
                use_cdn=False,
            )
        elif v in ("large_v3", "l_v3", "l3", "v3_large", "v3_l"):
            return cls(
                variant="large_v3",
                arch_version="v3",
                custom_channels=[64, 128, 256, 448, 576],
                custom_depths=[3, 5, 5, 3],
                neck_channels=256,
                num_queries=300,
                reg_max=16,
                p2_residual=True,
                p2_spd=True,
                lite_neck=True,
                dw_cls_head=True,
                head_channels=96,
                o2o_grad_scale=0.25,
                num_obj_classes=num_obj_classes,
                num_segm_classes=num_segm_classes,
                enable_segm=False,
                use_cdn=False,
            )
        elif v in ("xlarge_v3", "x_v3", "x3", "v3_xlarge", "v3_x"):
            return cls(
                variant="xlarge_v3",
                arch_version="v3",
                custom_channels=[80, 160, 320, 576, 704],
                custom_depths=[3, 6, 6, 3],
                neck_channels=320,
                num_queries=500,
                reg_max=16,
                p2_residual=True,
                p2_spd=True,
                lite_neck=True,
                dw_cls_head=True,
                head_channels=128,
                o2o_grad_scale=0.25,
                num_obj_classes=num_obj_classes,
                num_segm_classes=num_segm_classes,
                enable_segm=False,
                use_cdn=False,
            )
        elif v in ("small_v3_legacy", "s3_legacy"):
            return cls(
                variant="small_v3",
                arch_version="v3",
                custom_channels=[32, 64, 128, 256, 320],
                custom_depths=[2, 3, 3, 2],
                neck_channels=128,
                num_queries=300,
                reg_max=16,
                p2_residual=True,
                p2_spd=False,
                lite_neck=False,
                dw_cls_head=False,
                head_channels=64,
                o2o_grad_scale=0.0,
                num_obj_classes=num_obj_classes,
                num_segm_classes=num_segm_classes,
                enable_segm=False,
                use_cdn=False,
            )
        else:
            raise ValueError(
                f"Unknown STV-Net variant: {v}. Choose from: nano, micro, small, medium, large, xlarge, nano_v3, small_v3, medium_v3, large_v3, xlarge_v3."
            )

    @classmethod
    def nano(cls, num_classes: int = 2, **kwargs) -> "STVNetConfig":
        return cls.get_variant("nano", num_obj_classes=num_classes, num_segm_classes=num_classes, **kwargs)

    @classmethod
    def nano_plus(cls, num_classes: int = 2, **kwargs) -> "STVNetConfig":
        return cls.get_variant("nano_plus", num_obj_classes=num_classes, num_segm_classes=num_classes, **kwargs)

    @classmethod
    def micro(cls, num_classes: int = 2, **kwargs) -> "STVNetConfig":
        return cls.get_variant("micro", num_obj_classes=num_classes, num_segm_classes=num_classes, **kwargs)

    @classmethod
    def small(cls, num_classes: int = 2, **kwargs) -> "STVNetConfig":
        return cls.get_variant("small", num_obj_classes=num_classes, num_segm_classes=num_classes, **kwargs)

    @classmethod
    def small_plus(cls, num_classes: int = 2, **kwargs) -> "STVNetConfig":
        return cls.get_variant("small_plus", num_obj_classes=num_classes, num_segm_classes=num_classes, **kwargs)

    @classmethod
    def medium(cls, num_classes: int = 2, **kwargs) -> "STVNetConfig":
        return cls.get_variant("medium", num_obj_classes=num_classes, num_segm_classes=num_classes, **kwargs)

    @classmethod
    def large(cls, num_classes: int = 2, **kwargs) -> "STVNetConfig":
        return cls.get_variant("large", num_obj_classes=num_classes, num_segm_classes=num_classes, **kwargs)

    @classmethod
    def xlarge(cls, num_classes: int = 2, **kwargs) -> "STVNetConfig":
        return cls.get_variant("xlarge", num_obj_classes=num_classes, num_segm_classes=num_classes, **kwargs)

    @classmethod
    def nano_v3(cls, num_classes: int = 2, **kwargs) -> "STVNetConfig":
        return cls.get_variant("nano_v3", num_obj_classes=num_classes, num_segm_classes=num_classes, **kwargs)

    @classmethod
    def small_v3(cls, num_classes: int = 2, **kwargs) -> "STVNetConfig":
        return cls.get_variant("small_v3", num_obj_classes=num_classes, num_segm_classes=num_classes, **kwargs)

    @classmethod
    def medium_v3(cls, num_classes: int = 2, **kwargs) -> "STVNetConfig":
        return cls.get_variant("medium_v3", num_obj_classes=num_classes, num_segm_classes=num_classes, **kwargs)

    @classmethod
    def large_v3(cls, num_classes: int = 2, **kwargs) -> "STVNetConfig":
        return cls.get_variant("large_v3", num_obj_classes=num_classes, num_segm_classes=num_classes, **kwargs)

    @classmethod
    def xlarge_v3(cls, num_classes: int = 2, **kwargs) -> "STVNetConfig":
        return cls.get_variant("xlarge_v3", num_obj_classes=num_classes, num_segm_classes=num_classes, **kwargs)


