# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""Module containing ViT FPN backbone."""
from functools import partial

from detectron2.config import CfgNode as CN
from detectron2.modeling import BACKBONE_REGISTRY, FPN, Backbone
from detectron2.modeling.backbone.fpn import LastLevelMaxPool
from torch import nn

from llm_document_analysis.layoutanalyzer.models.dit.thirdparty.beit import (
    BEiT,
)


class ViTBackbone(Backbone):
    """ViT backbone for detectron2."""

    def __init__(
        self, drop_path, img_size, pos_type, out_indices, out_features
    ):
        super().__init__()

        pos_params = {}
        if pos_type == "abs":
            pos_params["use_abs_pos_emb"] = True
        elif pos_type == "shared_rel":
            pos_params["use_shared_rel_pos_bias"] = True
        elif pos_type == "rel":
            pos_params["use_rel_pos_bias"] = True

        self._out_features = out_features
        self._out_feature_channels = {f: 768 for f in out_features}
        self._out_feature_strides = {
            "layer3": 4,
            "layer5": 8,
            "layer7": 16,
            "layer11": 32,
        }

        self.backbone = BEiT(
            img_size=img_size,
            drop_path_rate=drop_path,
            patch_size=16,
            embed_dim=768,
            depth=12,
            num_classes=12,
            mlp_ratio=4,
            qkv_bias=True,
            norm_layer=partial(nn.LayerNorm, eps=1e-6),
            out_indices=out_indices,
            init_values=0.1,
            use_checkpoint=True,
            **pos_params,
        )

    def forward(self, x):
        x = self.backbone.forward_features(x)
        return dict(zip(self._out_features, x))

    @classmethod
    def build_from_cfg(cls, cfg):
        drop_path = cfg.MODEL.VIT.DROP_PATH
        img_size = cfg.MODEL.VIT.IMG_SIZE
        pos_type = cfg.MODEL.VIT.POS_TYPE
        out_indices = cfg.MODEL.VIT.OUT_INDICES
        out_features = cfg.MODEL.VIT.OUT_FEATURES

        return cls(
            drop_path=drop_path,
            img_size=img_size,
            pos_type=pos_type,
            out_indices=out_indices,
            out_features=out_features,
        )

    @classmethod
    def add_config(cls, cfg):
        cfg.MODEL.VIT = CN()
        cfg.MODEL.VIT.OUT_FEATURES = ["layer3", "layer5", "layer7", "layer11"]
        cfg.MODEL.VIT.OUT_INDICES = [3, 5, 7, 11]
        cfg.MODEL.VIT.IMG_SIZE = [224, 224]
        cfg.MODEL.VIT.POS_TYPE = "shared_rel"
        cfg.MODEL.VIT.DROP_PATH = 0.0
        cfg.MODEL.VIT.MODEL_KWARGS = "{}"
        cfg.SOLVER.OPTIMIZER = "ADAMW"
        cfg.SOLVER.BACKBONE_MULTIPLIER = 1.0
        cfg.AUG = CN()
        cfg.AUG.DETR = False


@BACKBONE_REGISTRY.register()
def build_vit_fpn_backbone(cfg, _):
    """Creates ViT based FPN backbone from config."""
    in_features = cfg.MODEL.FPN.IN_FEATURES
    out_channels = cfg.MODEL.FPN.OUT_CHANNELS
    norm = cfg.MODEL.FPN.NORM
    fuse_type = cfg.MODEL.FPN.FUSE_TYPE

    bottom_up = ViTBackbone.build_from_cfg(cfg)

    return FPN(
        bottom_up=bottom_up,
        in_features=in_features,
        out_channels=out_channels,
        norm=norm,
        top_block=LastLevelMaxPool(),
        fuse_type=fuse_type,
    )
