"""
SpaceTeknopoliVision-Net (STV-Net) Complete 7-Stage Hybrid Neuro-Transformer Model.

Section 3.1 & Section 3.7:
Integrates AnisoStem, ConvStage (GRDS+ECA), LinearFormerStage (2D-RoPE),
GlobalTransformerStage (Pre-RMSNorm+SwiGLU), BiFPN Neck, DeformDecoder, and DualHeads.
"""

import torch
import torch.nn as nn
from typing import Optional, List, Dict

from stv_net.config import STVNetConfig
from stv_net.modules.aniso_stem import STVAnisoStem
from stv_net.modules.grds import GRDSBlock, STVDownsample
from stv_net.modules.transformer import (
    STVLinearFormerBlock,
    STVGlobalTransformerBlock,
    build_2d_sincos_pos_embed,
)
from stv_net.modules.bifpn import STVBiFPN
from stv_net.modules.deform_decoder import (
    IoUDynamicQuerySelector,
    STVDeformDecoder,
    build_cdn_queries,
)
from stv_net.modules.heads import STVDualHeads, STVNetOutput


class STVNet(nn.Module):
    """
    STV-Net: 7-Stage End-to-End Hybrid Neuro-Transformer Architecture.
    Zero external heavy library dependencies.
    """
    def __init__(self, config: STVNetConfig):
        super().__init__()
        self.config = config
        c1, c2, c3, c4, c5 = config.channels
        l2, l3, l4, l5 = config.depths
        neck_c = config.neck_channels

        # =========================================================================
        # Stage 1: STV-AnisoStem 2.0 (Wavelet DWT + Anisotropic Re-param -> S2_0 at H/4 x W/4)
        # =========================================================================
        self.stem = STVAnisoStem(
            in_channels=3,
            c1=c1,
            c2=c2,
            use_wavelet=config.use_wavelet_stem,
            use_dsp=config.use_dsp_stem
        )

        # =========================================================================
        # Stage 2: STV-ConvStage (GRDS Blocks + Dynamic ECA)
        # =========================================================================
        # Stage 2a: High-frequency edge map S2 (H/4 x W/4)
        self.stage2a = nn.ModuleList([GRDSBlock(c2) for _ in range(l2)])

        # Stage 2b: Local texture map S3 (H/8 x W/8)
        self.down_2_to_3 = STVDownsample(c2, c3)
        self.stage2b = nn.ModuleList([GRDSBlock(c3) for _ in range(l3)])

        # =========================================================================
        # Stage 3: STV-LinearFormerStage (2D-RoPE + O(N) Linear Attention at H/16 x W/16)
        # =========================================================================
        self.down_3_to_4 = STVDownsample(c3, c4)
        self.stage3 = nn.ModuleList([
            STVLinearFormerBlock(c4, num_heads=config.num_deform_heads, drop_path=config.drop_path_rate)
            for _ in range(l4)
        ])

        # =========================================================================
        # Stage 4: STV-GlobalTransformerStage (Pre-RMSNorm + SwiGLU at H/32 x W/32)
        # =========================================================================
        self.down_4_to_5 = STVDownsample(c4, c5)
        self.stage4 = nn.ModuleList([
            STVGlobalTransformerBlock(c5, num_heads=config.num_deform_heads, drop_path=config.drop_path_rate)
            for _ in range(l5)
        ])

        # =========================================================================
        # Stage 5: STV-BiFPN-Neck (Weighted Fast-Normalized Fusion: {S3, S4, S5} -> {P3, P4, P5})
        # =========================================================================
        self.neck = STVBiFPN(in_channels_list=[c3, c4, c5], neck_channels=neck_c)

        # =========================================================================
        # Stage 6: STV-DeformDecoder (Dynamic Query Selector + MS-Deformable Attention)
        # =========================================================================
        self.query_selector = IoUDynamicQuerySelector(
            neck_channels=neck_c,
            num_obj_classes=config.num_obj_classes,
            num_queries=config.num_queries
        )
        self.decoder = STVDeformDecoder(
            d_model=neck_c,
            num_layers=config.decoder_depth,
            num_heads=config.num_deform_heads,
            num_levels=3,
            num_points=config.num_deform_points
        )

        # =========================================================================
        # Stage 7: STV-DualHeads (Iterative Box Refinement + Conditional Dynamic Mask)
        # =========================================================================
        self.heads = STVDualHeads(
            d_model=neck_c,
            c_s2=c2,
            num_obj_classes=config.num_obj_classes,
            num_segm_classes=config.num_segm_classes,
            c_proto=config.proto_channels,
            c_dyn=config.dyn_conv_channels,
            enable_segm=config.enable_segm
        )
        # Training-only label embedding for RT-DETR/DINO Contrastive Denoising (CDN)
        self.label_enc = nn.Embedding(config.num_obj_classes + 1, neck_c)
        self._stage4_pe_cache = {}
        self.use_gradient_checkpointing: bool = False

    def set_gradient_checkpointing(self, enabled: bool = True) -> None:
        """
        Enables or disables activation checkpointing (gradient checkpointing).
        When active during training, intermediate forward activation maps are discarded
        and recomputed on-the-fly during backward, slashing active step memory by 50-60%.
        """
        self.use_gradient_checkpointing = bool(enabled)

    def forward(
        self,
        x: torch.Tensor,
        targets: Optional[List[Dict[str, torch.Tensor]]] = None,
    ) -> STVNetOutput:
        """
        Forward pass for arbitrary resolutions (H, W divisible by 32).
        x: [B, 3, H, W]
        targets: optional training targets to activate Contrastive Denoising (CDN)
        """
        # 1. Stage 1: Stem -> [B, C2, H/4, W/4]
        s2 = self.stem(x)

        # 2. Stage 2: GRDS Blocks
        for blk in self.stage2a:
            s2 = blk(s2)

        s3 = self.down_2_to_3(s2) # [B, C3, H/8, W/8]
        for blk in self.stage2b:
            s3 = blk(s3)

        # 3. Stage 3: LinearFormer (2D-RoPE)
        s4 = self.down_3_to_4(s3) # [B, C4, H/16, W/16]
        _, _, h4, w4 = s4.shape
        s4_tokens = s4.flatten(2).transpose(1, 2) # [B, H/16*W/16, C4]
        for blk in self.stage3:
            if self.use_gradient_checkpointing and self.training:
                s4_tokens = torch.utils.checkpoint.checkpoint(blk, s4_tokens, h4, w4, use_reentrant=False)
            else:
                s4_tokens = blk(s4_tokens, h4, w4)
        s4 = s4_tokens.transpose(1, 2).view(-1, self.config.channels[3], h4, w4)

        # 4. Stage 4: Global Transformer (with cached 2D Sinusoidal Positional Encoding)
        s5 = self.down_4_to_5(s4) # [B, C5, H/32, W/32]
        _, _, h5, w5 = s5.shape
        s5_tokens = s5.flatten(2).transpose(1, 2) # [B, H/32*W/32, C5]
        pe_key = (h5, w5, s5_tokens.device, s5_tokens.dtype)
        s5_pe = self._stage4_pe_cache.get(pe_key)
        if s5_pe is None:
            s5_pe = build_2d_sincos_pos_embed(
                h5, w5, self.config.channels[4], s5_tokens.device, s5_tokens.dtype
            )
            if len(self._stage4_pe_cache) > 8:
                self._stage4_pe_cache.clear()
            self._stage4_pe_cache[pe_key] = s5_pe
        for blk in self.stage4:
            if self.use_gradient_checkpointing and self.training:
                s5_tokens = torch.utils.checkpoint.checkpoint(blk, s5_tokens, s5_pe, use_reentrant=False)
            else:
                s5_tokens = blk(s5_tokens, s5_pe)
        s5 = s5_tokens.transpose(1, 2).view(-1, self.config.channels[4], h5, w5)

        # 5. Stage 5: BiFPN Neck -> {P3, P4, P5}
        if self.use_gradient_checkpointing and self.training:
            p3, p4, p5 = torch.utils.checkpoint.checkpoint(self.neck, s3, s4, s5, use_reentrant=False)
        else:
            p3, p4, p5 = self.neck(s3, s4, s5)

        # 6. Stage 6: IoU-Aware Two-Stage Query Selection & Deformable Decoder
        q0, init_boxes, _, enc_logits, enc_boxes = self.query_selector([p3, p4, p5])

        # Optional training-only Contrastive Denoising (CDN) queries
        dn_meta = None
        dec_q_in = q0
        dec_b_in = init_boxes
        dec_attn_mask = None
        if self.training and targets is not None and getattr(self.config, "use_cdn", True):
            dn_meta = build_cdn_queries(
                targets=targets,
                label_enc=self.label_enc,
                num_classes=self.config.num_obj_classes,
                num_queries=q0.shape[1],
                device=q0.device,
                dtype=q0.dtype,
            )
            if dn_meta is not None:
                dec_q_in = torch.cat([dn_meta["dn_queries"], q0], dim=1)
                dec_b_in = torch.cat([dn_meta["dn_boxes"], init_boxes], dim=1)
                dec_attn_mask = dn_meta["attn_mask"]

        want_inter = self.training and len(self.decoder.layers) > 1
        if self.use_gradient_checkpointing and self.training and not want_inter:
            def _decoder_fwd(q, b, p3_in, p4_in, p5_in):
                return self.decoder(q, b, [p3_in, p4_in, p5_in], attn_mask=dec_attn_mask, return_intermediate=False)
            final_queries_all, refined_boxes_all, ref_boxes_inv_all = torch.utils.checkpoint.checkpoint(
                _decoder_fwd, dec_q_in, dec_b_in, p3, p4, p5, use_reentrant=False
            )
            inter_list = []
        else:
            dec_out = self.decoder(
                dec_q_in, dec_b_in, [p3, p4, p5], attn_mask=dec_attn_mask, return_intermediate=want_inter
            )
            if want_inter:
                final_queries_all, refined_boxes_all, ref_boxes_inv_all, inter_list = dec_out
            else:
                final_queries_all, refined_boxes_all, ref_boxes_inv_all = dec_out
                inter_list = []

        # Split DN and matching queries
        dn_outputs = None
        if dn_meta is not None:
            pad_size = dn_meta["pad_size"]
            dn_final_q = final_queries_all[:, :pad_size]
            dn_final_inv = ref_boxes_inv_all[:, :pad_size]
            final_queries = final_queries_all[:, pad_size:]
            ref_boxes_inv = ref_boxes_inv_all[:, pad_size:]

            dn_logits = self.heads.obj_cls_head(dn_final_q)
            dn_boxes = torch.sigmoid(self.heads.bbox_delta_mlp(dn_final_q) + dn_final_inv)
            aux_dn = []
            for iq, _, i_inv in inter_list:
                iq_dn = iq[:, :pad_size]
                i_inv_dn = i_inv[:, :pad_size]
                aux_dn.append({
                    "pred_obj_logits": self.heads.obj_cls_head(iq_dn),
                    "pred_boxes": torch.sigmoid(self.heads.bbox_delta_mlp(iq_dn) + i_inv_dn),
                })
            dn_outputs = {
                "pred_obj_logits": dn_logits,
                "pred_boxes": dn_boxes,
                "aux_dn": aux_dn,
                "dn_meta": dn_meta,
            }
        else:
            final_queries = final_queries_all
            ref_boxes_inv = ref_boxes_inv_all
            if self.training:
                # Keep label_enc participating in autograd graph when targets=None (unit tests / DDP safety)
                final_queries = final_queries + 0.0 * self.label_enc.weight.sum()

        # 7. Stage 7: Dual Detection and Dynamic Segmentation Heads
        outputs = self.heads(
            final_queries=final_queries,
            ref_boxes_inv=ref_boxes_inv,
            s2_features=s2,
            p3_features=p3
        )
        outputs.pred_enc_logits = enc_logits
        outputs.pred_enc_boxes = enc_boxes
        outputs.dn_outputs = dn_outputs

        # Intermediate decoder auxiliary supervision outputs (matching queries only)
        if inter_list:
            pad_offset = dn_meta["pad_size"] if dn_meta is not None else 0
            aux_list = []
            for iq, _, i_inv in inter_list:
                iq_m = iq[:, pad_offset:]
                i_inv_m = i_inv[:, pad_offset:]
                aux_list.append({
                    "pred_obj_logits": self.heads.obj_cls_head(iq_m),
                    "pred_boxes": torch.sigmoid(self.heads.bbox_delta_mlp(iq_m) + i_inv_m),
                })
            outputs.aux_outputs = aux_list

        return outputs

    def fuse_for_inference(self, fuse_bn: bool = True):
        """
        Fuses all structural re-parameterizable components across the network
        (AnisoStem, ConvStage GRDS blocks, STVDownsample Conv+BN, BiFPN GRDS + lateral Conv+BN).
        """
        self.stem.fuse_for_inference()
        for blk in self.stage2a:
            blk.fuse_reparam(fuse_bn=fuse_bn)
        for blk in self.stage2b:
            blk.fuse_reparam(fuse_bn=fuse_bn)
        if fuse_bn:
            self.down_2_to_3.fuse_reparam()
            self.down_3_to_4.fuse_reparam()
            self.down_4_to_5.fuse_reparam()
        self.neck.fuse_for_inference(fuse_bn=fuse_bn)

    @classmethod
    def build(
        cls,
        variant: str = "nano",
        num_obj_classes: int = 2,
        num_segm_classes: int = 2,
        enable_segm: bool = True,
        num_queries: Optional[int] = None,
        use_cdn: bool = True,
    ) -> "STVNet":
        """Factory method to construct configured STV-Net variants."""
        cfg = STVNetConfig.get_variant(
            variant=variant,
            num_obj_classes=num_obj_classes,
            num_segm_classes=num_segm_classes,
            enable_segm=enable_segm,
            num_queries=num_queries,
            use_cdn=use_cdn,
        )
        return cls(cfg)
