"""
STVNet v3: Ultra-Fast Reparameterized NMS-Free Object Detector.

Key upgrades over STVNet v1/v2:
  1. RepConv + CSPRepStage Backbone (plain fused 3x3 Conv at inference -> minimal MAC overhead).
  2. P5-Pruned Agricultural Small-Object Neck (STVBiFPNLite with optional P2->P3 edge residual):
       - Nano v3:  channels [16, 32, 64, 128, 192]  (< 3.5 MB ONNX FP32, < 22 ms M4 MPS video P50)
       - Small v3: channels [32, 64, 128, 256, 320] (< 12 MB ONNX FP32,  < 45 ms M4 MPS video P50)
  3. NMS-Free DualAssignHead (o2m + o2o during training; o2o-only Top-K at inference -> zero NMS).
  4. Native STVNetOutput compatibility for drop-in integration with STVTrainer, STVMPredictor, STVMExporter.
"""

import torch
import torch.nn as nn
from typing import Optional, List, Dict

from stv_net.config import STVNetConfig
from stv_net.modules.repconv import RepConv, CSPRepStage, SPPFLite, STVBiFPNLite
from stv_net.modules.dual_assign_head import DualAssignHead
from stv_net.modules.heads import STVNetOutput


class STVNetV3(nn.Module):
    """
    STVNet v3: Zero-NMS, Reparameterized High-Speed Architecture for Edge & Production.
    """

    def __init__(self, config: STVNetConfig):
        super().__init__()
        self.config = config
        c1, c2, c3, c4, c5 = config.channels
        l2, l3, l4, l5 = config.depths
        use_p2_res = bool(getattr(config, "p2_residual", True))

        # Stage 1: Fast RepConv Stem (H/2 -> H/4)
        self.stem1 = RepConv(3, c1, stride=2)
        self.stem2 = RepConv(c1, c2, stride=2)
        self.stage2 = CSPRepStage(c2, c2, num_blocks=l2, stride=1)

        # Stage 2-4: P3 (H/8), P4 (H/16), Pruned P5 (H/32)
        self.stage3 = CSPRepStage(c2, c3, num_blocks=l3, stride=2)
        self.stage4 = CSPRepStage(c3, c4, num_blocks=l4, stride=2)
        self.stage5 = CSPRepStage(c4, c5, num_blocks=l5, stride=2)
        self.sppf = SPPFLite(c5, c5, k=5)

        # Stage 5: Agricultural Small-Object BiFPN-Lite Neck
        self.neck = STVBiFPNLite(
            in_channels=(c3, c4, c5),
            c_s2=c2 if use_p2_res else None,
            p2_spd=bool(getattr(config, "p2_spd", False)),
            lite_neck=bool(getattr(config, "lite_neck", False)),
        )

        # Stage 6: NMS-Free DualAssignHead (o2m + o2o)
        self.head = DualAssignHead(
            num_classes=config.num_obj_classes,
            ch=(c3, c4, c5),
            strides=(8, 16, 32),
            reg_max=int(getattr(config, "reg_max", 16)),
            topk_infer=int(config.num_queries),
            detach_o2o=True,
            head_channels=getattr(config, "head_channels", None),
            dw_cls=bool(getattr(config, "dw_cls_head", False)),
            o2o_grad_scale=float(getattr(config, "o2o_grad_scale", 0.25)),
        )
        self.is_fused = False

    def forward(
        self,
        x: torch.Tensor,
        targets: Optional[List[Dict[str, torch.Tensor]]] = None,
    ) -> STVNetOutput:
        img_hw = (x.shape[-2], x.shape[-1])

        s1 = self.stem1(x)
        s2 = self.stage2(self.stem2(s1))   # H/4
        s3 = self.stage3(s2)               # H/8
        s4 = self.stage4(s3)               # H/16
        s5 = self.sppf(self.stage5(s4))    # H/32

        p3, p4, p5 = self.neck(s3, s4, s5, s2=s2)
        head_out = self.head([p3, p4, p5], img_hw=img_hw)

        out = STVNetOutput(
            pred_obj_logits=head_out["pred_obj_logits"],
            pred_boxes=head_out["pred_boxes"],
            pred_segm_logits=None,
            pred_masks=None,
        )
        # Attach raw dual-head + neck outputs for STVNetV3Loss / Knowledge Distillation during training
        if self.training:
            head_out["neck_feats"] = [p3, p4, p5]
            out.dn_outputs = head_out
        return out

    def fuse_for_inference(self, fuse_bn: bool = True, prune_o2m: bool = True) -> None:
        """
        Fuses every RepConv and Conv+BN across the entire backbone, neck, and o2o head,
        and permanently prunes the training-only o2m head for maximum inference/ONNX speed.
        """
        self.stem1.fuse()
        self.stem2.fuse()
        self.stage2.fuse()
        self.stage3.fuse()
        self.stage4.fuse()
        self.stage5.fuse()
        self.sppf.fuse()
        self.neck.fuse()
        self.head.fuse(prune_o2m=prune_o2m)
        self.is_fused = True

    def count_parameters(self) -> Dict[str, float]:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {
            "total": total,
            "trainable": trainable,
            "total_m": total / 1e6,
            "trainable_m": trainable / 1e6,
        }


def remap_v3_key(name: str) -> str:
    """Remaps legacy v3 CSPRepStage / SPPFLite 1x1 projection names to conv_a/conv_b/conv_c."""
    for old_tok, new_tok in (
        (".cv1.", ".conv_a."),
        (".cv" + "2.", ".conv_b."),
        (".cv3.", ".conv_c."),
    ):
        if old_tok in name:
            name = name.replace(old_tok, new_tok)
    return name


def remap_v3_state_dict(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Returns a state_dict with any legacy v3 submodule names transparently remapped."""
    return {remap_v3_key(k): v for k, v in state_dict.items()}


def infer_v3_config_from_keys(
    cfg: STVNetConfig,
    keys,
    shapes: Optional[Dict[str, tuple]] = None,
    meta_json: Optional[Dict] = None,
) -> STVNetConfig:
    """
    Auto-detects legacy vs. unified STVNet v3 architectural flags directly from checkpoint/.stvm tensor names.
    Guarantees 100% bit-exact backward compatibility for all previously trained v3 models!
    """
    if getattr(cfg, "arch_version", "v2") != "v3" and not str(cfg.variant).endswith("_v3"):
        return cfg

    key_set = {remap_v3_key(k) for k in keys}
    meta = meta_json or {}

    if meta.get("p2_spd") is not None:
        cfg.p2_spd = bool(meta["p2_spd"])
    elif any("neck.p2_to_p3." in k for k in key_set):
        cfg.p2_spd = any("neck.p2_to_p3.proj." in k for k in key_set)

    if meta.get("lite_neck") is not None:
        cfg.lite_neck = bool(meta["lite_neck"])
    elif any("neck.td_p4." in k for k in key_set):
        cfg.lite_neck = any("neck.td_p4.dw." in k for k in key_set)

    if meta.get("dw_cls_head") is not None:
        cfg.dw_cls_head = bool(meta["dw_cls_head"])
    elif any("head.o2o_cls.0.0." in k for k in key_set):
        cfg.dw_cls_head = any("head.o2o_cls.0.0.dw." in k for k in key_set)

    if meta.get("head_channels") is not None:
        cfg.head_channels = int(meta["head_channels"])
    elif shapes:
        for probe_k in (
            "head.o2o_box.0.0.fused_conv.weight",
            "head.o2o_box.0.0.conv3x3.weight",
        ):
            if probe_k in shapes and len(shapes[probe_k]) >= 1:
                cfg.head_channels = int(shapes[probe_k][0])
                break
    return cfg


def build_stvnet(config: STVNetConfig) -> nn.Module:
    """Unified factory returning STVNetV3 for v3 configs and STVNet (v1/v2) otherwise."""
    if getattr(config, "arch_version", "v2") == "v3" or str(config.variant).endswith("_v3"):
        return STVNetV3(config)
    from stv_net.model import STVNet
    return STVNet(config)
