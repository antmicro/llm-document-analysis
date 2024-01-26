# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""Module containing DiT."""

from typing import Any

import detectron2.data.transforms as T
import torch
from detectron2.checkpoint import DetectionCheckpointer
from detectron2.config import get_cfg
from detectron2.modeling import build_model

from llm_document_analysis.layoutanalyzer.models.base import Model, ModelPred
from llm_document_analysis.layoutanalyzer.models.dit.backbone import (
    ViTBackbone,
)
from llm_document_analysis.layoutanalyzer.page import BBox


class DiTModel(Model):
    """Wrapper for DiT."""

    def __init__(
        self, batch_size, config_file=None, weights_file=None, **kwargs
    ):
        super().__init__(batch_size=batch_size)

        if config_file is None:
            raise ValueError("Config should be provided")

        if weights_file is None:
            raise ValueError("Weights should be provided")

        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        self.cfg = self._prepare_cfg(config_file, weights_file, self.device)
        self.model = self._prepare_model()
        self.t = self._prepare_transform()

        self.input_format = self.cfg.INPUT.FORMAT

    def _prepare_cfg(self, config_file, weights_file, device):
        """
        Build detectron2 configuration from the provided config.
        """
        cfg = get_cfg()
        ViTBackbone.add_config(cfg)
        cfg.merge_from_file(config_file)
        cfg.MODEL.WEIGHTS = weights_file
        cfg.MODEL.DEVICE = device

        return cfg

    def _prepare_model(self):
        """
        Build model from the configuration and load its weights.
        """
        model = build_model(self.cfg)
        model.eval()

        checkpointer = DetectionCheckpointer(model)
        checkpointer.load(self.cfg.MODEL.WEIGHTS)

        return model

    def _prepare_transform(self):
        """
        Return a transform that resizes image by changing its shorter edge
        to INPUT.MIN_SIZE_TEST, while ensuring that the longer edge is
        shorter than INPUT.MAX_SIZE_TEST. The aspect ratio is preserved.
        """
        return T.ResizeShortestEdge(
            [self.cfg.INPUT.MIN_SIZE_TEST, self.cfg.INPUT.MIN_SIZE_TEST],
            self.cfg.INPUT.MAX_SIZE_TEST,
        )

    def _predict(self, images: list[Any]) -> list[list[ModelPred]]:
        with torch.no_grad():
            inputs = []
            for original_im in images:
                if self.input_format == "RGB":
                    original_im = original_im[:, :, ::-1]
                h, w = original_im.shape[:2]
                im = self.t.get_transform(original_im).apply_image(original_im)
                im = torch.as_tensor(im.astype("float32").transpose(2, 0, 1))
                im.to(self.device)

                inputs.append(
                    {
                        "image": im,
                        "height": h,
                        "width": w,
                    }
                )

            preds = self.model(inputs)

            out = []

            for pred in preds:
                es = []
                for i in range(len(pred["instances"])):
                    e = pred["instances"][i]
                    e = e.to("cpu").get_fields()
                    bbox = tuple(e["pred_boxes"].tensor.flatten().tolist())
                    score = e["scores"].item()
                    pred_class = e["pred_classes"].item()

                    es.append(
                        ModelPred(
                            bbox=BBox(*bbox),
                            score=score,
                            pred=pred_class,
                        )
                    )

                out.append(es)

            return out
